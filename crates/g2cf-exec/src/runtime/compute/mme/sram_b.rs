// SPDX-License-Identifier: MIT OR Apache-2.0
//! Standalone opt-in qualification. Two 24 MiB slices share the 48 MiB
//! fabric SRAM. The active ranges exercise opposite ends of that aperture.
//! TPC expands packed nibbles into one slice while the MME reads the other.
use super::*;
use crate::{
    golden::bf16,
    kernel::Kernel,
    packets::{
        SyncPool,
        dag::{CompactTrain, Dag, Fusion, KernelBinding, Node, Operation, Signaling, WorkKind},
    },
    runtime::dag::{DagConfig, DagSession, ResidentBuffer},
    tpc::{
        Cache, IndexSpace, Launch, Tensor,
        native::quant::{Operation as Quant, Plan},
    },
};
use g2cf_mme_desc::BLayout;

const PAD: usize = 4096;
const COUNT: u32 = 2;
const HEIGHT: u32 = 384;
const WIDTH: u32 = 512;
const TPC_ROWS: u32 = COUNT * HEIGHT;
const SLOTS: u32 = 3;
const ROWS: u32 = 5;
const ROUTES: u64 = SLOTS as u64 * COMPACT_SLOT_BYTES as u64;
const SOURCE: u64 = TPC_ROWS as u64 * 256;
const SCALES: u64 = TPC_ROWS as u64 * 8;
const HALF: u64 = SRAM_BYTES / 2;
const CAPS: u32 = CAP_ALL
    | CAP_COMPACT_SRAM_B
    | CAP_COMPACT_PITCHES
    | report::CAP_REPORTS
    | profile::CAP_PROFILES;

#[derive(Clone, Copy, Debug)]
struct Shape {
    layout: BLayout,
    k: u32,
    n: u32,
    pitches: [u32; 3],
    bytes: u32,
}

const SHAPES: [Shape; 2] = [
    Shape {
        layout: BLayout::Kn,
        k: HEIGHT,
        n: WIDTH,
        pitches: [HEIGHT, WIDTH, WIDTH],
        bytes: 2,
    },
    Shape {
        layout: BLayout::Nk,
        k: WIDTH,
        n: HEIGHT,
        pitches: [WIDTH + 3, WIDTH + 128, HEIGHT + 11],
        bytes: 1,
    },
];

#[derive(Clone, Copy)]
struct Buffers<T> {
    source: T,
    scales: T,
    bank: T,
    a: T,
    c: T,
}

impl Buffers<ResidentBuffer> {
    fn spans(self) -> Buffers<Span> {
        Buffers {
            source: self.source.span(),
            scales: self.scales.span(),
            bank: self.bank.span(),
            a: self.a.span(),
            c: self.c.span(),
        }
    }
}

struct Data {
    source: Vec<u8>,
    scales: Vec<u8>,
    a: Vec<u8>,
    b: Vec<u8>,
    c: Vec<u8>,
    routes: Vec<u8>,
}

impl Shape {
    fn plan(self) -> Plan {
        Plan {
            kernel: if self.bytes == 2 {
                Quant::U4Bf16
            } else {
                Quant::U4Fp8
            },
            lanes: WIDTH,
            unroll: 1,
        }
    }

    fn input(self, slot: u32) -> Input {
        if self.bytes == 2 {
            Input::Bf16
        } else if slot < 2 {
            Input::Fp8_143 {
                bias_a: 7,
                bias_b: 11,
            }
        } else {
            Input::Fp8_143 {
                bias_a: 3,
                bias_b: 7,
            }
        }
    }

    fn sizes(self) -> [u64; 3] {
        let [lda, ldb, ldc] = self.pitches;
        let rows = SLOTS * ROWS;
        [
            u64::from(((rows - 1) * lda + self.k) * self.bytes),
            u64::from(((TPC_ROWS - 1) * ldb + WIDTH) * self.bytes),
            u64::from(((rows - 1) * ldc + self.n) * 2),
        ]
    }

    fn bank_start(self, i: usize) -> u64 {
        if i == 0 {
            0
        } else {
            HALF - self.sizes()[1] - 2 * PAD as u64
        }
    }

    fn allocate<T>(self, bank: T, mut hbm: impl FnMut(u64) -> Result<T>) -> Result<Buffers<T>> {
        let [a, _, c] = self.sizes();
        Ok(Buffers {
            source: hbm(SOURCE)?,
            scales: hbm(SCALES)?,
            bank,
            a: hbm(a)?,
            c: hbm(c + 2 * PAD as u64)?,
        })
    }

    fn graph(
        self,
        spans: [Buffers<Span>; 2],
        routes: Span,
        explicit: bool,
        mut launch: impl FnMut(&[Tensor], IndexSpace, Cache) -> Result<Launch>,
    ) -> Result<Vec<Node>> {
        let [_, b_bytes, c_bytes] = self.sizes();
        let mut nodes = Vec::new();
        for (i, s) in spans.into_iter().enumerate() {
            let b = s.bank.subspan(self.bank_start(i) + PAD as u64, b_bytes)?;
            let c = s.c.subspan(PAD as u64, c_bytes)?;
            let mut dst = Tensor::dense(b, &[WIDTH, TPC_ROWS])?;
            dst.stride[1] = self.pitches[1];
            let tensors = [
                Tensor::dense(s.source, &[256, TPC_ROWS])?,
                Tensor::dense(s.scales, &[4, TPC_ROWS])?,
                dst,
            ];
            let space = IndexSpace {
                base: [0; 5],
                grid: [1, TPC_ROWS, 1, 1, 1],
                box_size: [1, TPC_ROWS / 24, 1, 1, 1],
                first_tpc: 0,
            };
            let cache = if i == 0 {
                Cache::Prefetch
            } else {
                Cache::Resident
            };
            let producer = nodes.len();
            nodes.push(Node {
                op: Operation::Tpc(launch(&tensors, space, cache)?),
                after: vec![],
            });
            let train = CompactTrain::with_layout(
                self.k,
                self.n,
                ROWS,
                SLOTS,
                &[(2, self.input(0)), (SLOTS, self.input(2))],
                s.a,
                b,
                COUNT,
                HEIGHT * self.pitches[1] * self.bytes,
                c,
                routes.subspan(i as u64 * ROUTES, ROUTES)?,
                self.layout,
                self.pitches,
            )?;
            nodes.push(Node {
                op: Operation::CompactMme(train),
                after: if explicit { vec![producer] } else { vec![] },
            });
        }
        Ok(nodes)
    }

    // All operands are small positive integers. Every product, reduction and
    // bias-adjusted result is exact in FP32. Round only the final BF16 store.
    fn data(self, bank: usize, step: usize) -> Data {
        let [a_bytes, b_bytes, c_bytes] = self.sizes().map(|v| v as usize);
        let [lda, ldb, ldc] = self.pitches.map(|v| v as usize);
        let (k, n, width) = (self.k as usize, self.n as usize, self.bytes as usize);
        let mut data = Data {
            source: vec![0; SOURCE as usize],
            scales: vec![0; SCALES as usize],
            a: vec![0x5a; a_bytes],
            b: vec![POISON; b_bytes + 2 * PAD],
            c: vec![POISON; c_bytes + 2 * PAD],
            routes: Vec::new(),
        };
        let store = |out: &mut [u8], pos: usize, v: u32| {
            let x = v as f32;
            if width == 2 {
                out[2 * pos..2 * pos + 2].copy_from_slice(&bf16(x).to_le_bytes());
            } else {
                let bits = x.to_bits();
                out[pos] = ((((bits >> 23) - 120) << 3) | ((bits >> 20) & 7)) as u8;
            }
        };
        let mut weights = vec![0; (TPC_ROWS * WIDTH) as usize];
        for row in 0..TPC_ROWS as usize {
            for group in 0..4 {
                let scale = 1 + ((row + group + step + bank) & 1) as u32;
                let offset = 2 * (4 * row + group);
                data.scales[offset..offset + 2].copy_from_slice(&bf16(scale as f32).to_le_bytes());
                for col in group * 128..(group + 1) * 128 {
                    let x = 1
                        + ((row * 3 + row / 7 + col * 5 + col / 11 + bank * 4 + step * 2) % 7)
                            as u32;
                    let idx = row * WIDTH as usize + col;
                    data.source[idx / 2] |= (x as u8) << (4 * (idx % 2));
                    weights[idx] = x * scale;
                    store(&mut data.b[PAD..], row * ldb + col, x * scale);
                }
            }
        }
        for slot in 0..SLOTS as usize {
            let active = [ROWS as usize, 0, 2 + step % 3][slot];
            let id = if active == 0 {
                0
            } else {
                (bank + step + usize::from(slot == 2)) % COUNT as usize
            };
            data.routes.extend(
                G2cfMmeCompactSlot {
                    expert_id: id as u16,
                    m_rows: active as u16,
                }
                .to_le_bytes(),
            );
            let factor = match self.input(slot as u32) {
                Input::Bf16 => 1.,
                Input::Fp8_143 { bias_a, bias_b } => {
                    2.0f32.powi(14 - i32::from(bias_a) - i32::from(bias_b))
                }
            };
            for row in 0..ROWS as usize {
                let r = slot * ROWS as usize + row;
                let a_value =
                    |p: usize| 1 + ((r * 3 + bank * 5 + step + p * 7 + p / 3) % 13) as u32;
                for p in 0..k {
                    store(&mut data.a, r * lda + p, a_value(p));
                }
                if row < active {
                    for col in 0..n {
                        let mut sum = 0;
                        for p in 0..k {
                            let b = match self.layout {
                                BLayout::Kn => p * n + col,
                                BLayout::Nk => col * k + p,
                            };
                            sum += a_value(p) * weights[id * k * n + b];
                        }
                        let value = bf16(sum as f32 * factor);
                        let offset = PAD + 2 * (r * ldc + col);
                        data.c[offset..offset + 2].copy_from_slice(&value.to_le_bytes());
                    }
                }
            }
        }
        data
    }
}

fn pair_selected(report: Option<&crate::packets::dag::ScheduleReport>) -> bool {
    report.is_some_and(|r| {
        r.groups.iter().any(|g| {
            matches!(g.kind, WorkKind::IndependentCompact { compact: 1 })
                && g.nodes.len() == 2
                && g.nodes.contains(&1)
                && g.nodes.contains(&2)
        })
    })
}

/// Build the exact authenticated producer and Compact programs offline.
pub fn compact_sram_b_offline() -> Result<()> {
    for shape in SHAPES {
        let plan = shape.plan();
        let image = plan.emit()?;
        let auth = plan.authenticate(Kernel::binary(&image)?)?;
        let data = shape.data(0, 0);
        let mut row = vec![0; (WIDTH * shape.bytes) as usize];
        for i in 0..TPC_ROWS as usize {
            crate::tpc::native::quant::reference::row(
                plan,
                &[
                    &data.source[256 * i..256 * (i + 1)],
                    &data.scales[8 * i..8 * (i + 1)],
                ],
                &mut row,
            )?;
            let start = PAD + i * (shape.pitches[1] * shape.bytes) as usize;
            if data.b[start..start + row.len()] != row {
                return Err("native U4 and independent host references disagree".into());
            }
        }
        let mut hbm = Arena::hbm(0x1001_6000_8000_0000, 32 << 20)?;
        let mut sram = Arena::sram(SRAM_BYTES)?;
        let mut allocate = || {
            shape.allocate(sram.persistent(HALF, 128)?, |len| {
                Ok(hbm.persistent(len, 128)?)
            })
        };
        let spans = [allocate()?, allocate()?];
        let table = hbm.persistent(4096, 4096)?;
        let routes = hbm.persistent(2 * ROUTES, 128)?;
        let mut owned = vec![routes];
        for side in spans {
            owned.extend([side.source, side.scales, side.bank, side.a, side.c]);
        }
        let code = Arena::hbm(0x1001_6000_5100_0000, crate::tpc::KERNEL_BYTES)?.backing();
        let commands = Arena::hbm(0x1001_6000_5000_0000, 1 << 20)?.backing();
        let kernels = [KernelBinding::from_authenticated(code, &auth)];
        let mut launch_owned = owned.clone();
        launch_owned.push(code);
        let graph = |explicit| {
            shape.graph(spans, routes, explicit, |t, space, cache| {
                Ok(auth.launch(&launch_owned, code, t, &[], space, cache)?)
            })
        };
        let pool = SyncPool::new(0x1000_007f_fc50_0000, 512, 8, 640, 24)?;
        let compile = |nodes: &[Node], policy| {
            Dag::new_with_capabilities(
                nodes,
                &owned,
                commands,
                &kernels,
                &pool,
                None,
                Signaling::Fused {
                    table: Some(table),
                    depth: 128,
                    policy,
                },
            )
        };
        let unfenced = graph(false)?;
        if compile(&unfenced, Fusion::WidePairs).is_ok() {
            return Err("accepted a Compact B writer without a producer edge".into());
        }
        let inferred = Dag::with_data_dependencies(unfenced, &owned)?;
        let explicit = graph(true)?;
        if inferred[1].after != [0] || inferred[3].after != [2] {
            return Err("missing inferred SRAM B edge".into());
        }
        for policy in [Fusion::FastSync, Fusion::WidePairs] {
            let d = compile(&inferred, policy)?;
            let control = compile(&explicit, policy)?;
            if d.image() != control.image() || d.counters() != control.counters() {
                return Err("SRAM B inferred fences differ from explicit fences".into());
            }
            let compact = d.compact_plan().ok_or("missing Compact table")?;
            compact.validate_caps(CAPS)?;
            if compact.validate_caps(CAPS & !CAP_COMPACT_SRAM_B).is_ok()
                || shape.layout == BLayout::Nk
                    && compact.validate_caps(CAPS & !CAP_COMPACT_PITCHES).is_ok()
            {
                return Err("legacy image accepted extended Compact plan".into());
            }
            if matches!(policy, Fusion::WidePairs) && !pair_selected(d.schedule_report()) {
                return Err(
                    format!("no independent TPC/MME pair: {:?}", d.schedule_report()).into(),
                );
            }
            println!(
                "offline {:?} {:?} increments={} SOB={:?}",
                plan.kernel,
                if matches!(policy, Fusion::WidePairs) {
                    "wide"
                } else {
                    "fast"
                },
                d.increments(),
                d.counters()
            );
        }
    }
    Ok(())
}

fn exact(name: &str, actual: &[u8], expected: &[u8]) -> Result<()> {
    if actual.len() != expected.len() {
        return Err(format!("{name} length changed").into());
    }
    if let Some(i) = actual.iter().zip(expected).position(|(a, b)| a != b) {
        return Err(format!(
            "{name} byte {i} got {:#04x}, expected {:#04x}",
            actual[i], expected[i]
        )
        .into());
    }
    Ok(())
}

fn run_shape(owner: &mut DagSession, shape: Shape, banks: [ResidentBuffer; 2]) -> Result<()> {
    let plan = shape.plan();
    let image = plan.emit()?;
    let auth = plan.authenticate(Kernel::binary(&image)?)?;
    let code = owner.stage_kernel(&auth)?;
    let mut allocate = |b| shape.allocate(b, |len| owner.alloc_hbm(len));
    let sides = [allocate(banks[0])?, allocate(banks[1])?];
    let routes = owner.alloc_compact_routes(2 * ROUTES)?;
    let spans = sides.map(Buffers::spans);
    let serial = owner.prepare_fast_sync(|binder| {
        shape.graph(spans, routes.span(), true, |t, space, cache| {
            binder.tpc_launch(code, &auth, t, &[], space, cache)
        })
    })?;
    let wide = owner.prepare_wide_pairs(|binder| {
        let nodes = shape.graph(spans, routes.span(), false, |t, space, cache| {
            binder.tpc_launch(code, &auth, t, &[], space, cache)
        })?;
        binder.with_data_dependencies(nodes)
    })?;
    if !pair_selected(wide.schedule_report())
        || wide.increments() != 7
        || serial.increments() != 8
        || [&serial, &wide]
            .iter()
            .any(|p| p.counters() != [4, 48] || p.compact_records() != Some(4))
    {
        return Err("unexpected ping-pong schedule, counters or work-descriptor count".into());
    }
    for step in 0..4 {
        let retained = step >= 2;
        if step == 2 {
            owner.restore_mme_passthrough()?;
            owner.set_mme_completion_reports(true)?;
            owner.install_compact_profiles(&[&wide])?;
        }
        let program = if step == 0 { &serial } else { &wide };
        let data = [shape.data(0, step), shape.data(1, step)];
        let mut route_image = Vec::new();
        for (i, (side, d)) in sides.iter().zip(&data).enumerate() {
            owner.upload(side.source, &d.source)?;
            owner.upload(side.scales, &d.scales)?;
            owner.upload(side.a, &d.a)?;
            owner.upload(side.c, &vec![POISON; d.c.len()])?;
            // Poison both complete work areas on each replay. Only the
            // TPC writer can supply a valid matrix to the MME.
            owner.upload_range(side.bank, shape.bank_start(i), &vec![POISON; d.b.len()])?;
            route_image.extend_from_slice(&d.routes);
        }
        owner.upload(routes, &route_image)?;
        let before = owner.completions();
        let result = owner.run(program)?;
        let after = owner.completions();
        let want = [
            before[0] + u64::from(program.increments()),
            before[1],
            before[2] + u64::from(retained),
        ];
        if after != want
            || result.compute_increments != program.increments()
            || (
                result.mme_patched,
                result.mme_skipped,
                result.mme_passthrough,
            ) != (4, 2, 0)
            || result.sobs != [4, 48, 0, 0, 0, 0, 0, 0]
        {
            return Err(format!(
                "ping-pong counters {before:?} -> {after:?}, wanted {want:?}: {result:?}"
            )
            .into());
        }
        for (i, (side, d)) in sides.iter().zip(&data).enumerate() {
            let bank = owner.download_range(side.bank, shape.bank_start(i), d.b.len() as u64)?;
            exact("SRAM B including gaps and guards", &bank, &d.b)?;
            exact(
                "BF16 C including nulls, unused rows and guards",
                &owner.download(side.c)?,
                &d.c,
            )?;
            exact("packed U4 source", &owner.download(side.source)?, &d.source)?;
            exact("group scales", &owner.download(side.scales)?, &d.scales)?;
            exact("A", &owner.download(side.a)?, &d.a)?;
        }
        exact("routes", &owner.download(routes)?, &route_image)?;
        println!(
            "PASS {:?} step={step} retained={retained} increments={} SOB={:?} patched=4 skipped=2 exact banks, guards and C",
            plan.kernel, result.compute_increments, result.sobs
        );
    }
    owner.evict_compact_profiles()?;
    owner.set_mme_completion_reports(false)?;
    owner.restore_mme_passthrough()?;
    owner.release(serial)?;
    owner.release(wide)?;
    Ok(())
}

/// On an exclusively leased card, qualify both packed U4 producer kernels,
/// unpaired and paired schedules, ordinary and retained tables, and mode 0.
pub fn compact_sram_b_check() -> Result<()> {
    compact_sram_b_offline()?;
    let mut owner = DagSession::open_compact_mme_sram_b(DagConfig::default())?;
    let boot = owner.mme_counters()?.ok_or("no MME firmware pair")?;
    if boot
        .iter()
        .any(|c| c.caps != CAPS || c.mode != MODE_PASSTHROUGH)
        || owner.sram_capacity() != SRAM_BYTES
    {
        return Err("unexpected SRAM aperture or Compact capabilities".into());
    }
    let banks = [owner.alloc_sram(HALF)?, owner.alloc_sram(HALF)?];
    for shape in SHAPES {
        run_shape(&mut owner, shape, banks)?;
        let after = owner.mme_counters()?.ok_or("lost MME firmware pair")?;
        for (initial, c) in boot.iter().zip(after) {
            if c.mode != MODE_PASSTHROUGH
                || c.flags != 0
                || c.fault_code != 0
                || c.ack_status != 0
                || [c.win_msb, c.win_lsb, c.win_ofs]
                    != [initial.win_msb, initial.win_lsb, initial.win_ofs]
            {
                return Err(format!("unclean MME passthrough restore {c:?}").into());
            }
        }
    }
    println!(
        "PASS two guarded SRAM B banks, both MME ARCs restored mode 0 and original HBM2 windows"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn compact_sram_b_ping_pong() {
        compact_sram_b_offline().unwrap();
    }
}
