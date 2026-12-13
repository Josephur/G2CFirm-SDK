// SPDX-License-Identifier: MIT OR Apache-2.0
//! Stock-SCAL, resident BF16 chain. The paired control uses a disjoint
//! source, so it measures independent dispatches only.
use super::*;
use crate::{
    packets::MmeTpcMme,
    runtime::submit::Timing,
    tpc::{Authenticated, Cache, IndexSpace, KERNEL_BYTES, Launch, Tensor},
};
use g2cf_mme_desc::{Bf16Matrix, K};

const M: u32 = 47;
const ROWS: u32 = M * N / 128;
const SAMPLES: usize = 16;
const BIASES: [i16; 2] = [2, -4];
const COMMAND_PAGES: u64 = 10;
const DATA_WINDOW: u64 = 8 << 20;
const _: () = assert!(ROWS == 23 * 16 + 8);

// Per placement, with two warm-up pairs included.
const PAIRS: u64 = SAMPLES as u64 + 2;
const COMPUTE: u64 = 2 + 5 * PAIRS;
const TX: u64 = 18 + 10 * PAIRS;
const RX: u64 = 17 + 11 * PAIRS;

// Keep every combination of the high and low words of successive tensor
// pointers mapped to this test, even if an address update regresses. SCAL
// already owns the global pool. Reserve room to choose the HBM offset,
// then use just the first DATA_WINDOW bytes at matching low addresses.
fn paired_window(hbm: Span, sram: Span) -> Result<Span> {
    let offset = (sram.address() as u32).wrapping_sub(hbm.address() as u32);
    let window = hbm.subspan(u64::from(offset), DATA_WINDOW)?;
    if window.overlaps(sram)
        || sram.bytes() < DATA_WINDOW
        || (window.address() as u32)
            .checked_add(DATA_WINDOW as u32 - 1)
            .is_none()
    {
        return Err("unmatched address windows".into());
    }
    Ok(window)
}

#[derive(Clone, Copy)]
struct Guarded {
    whole: Span,
    body: Span,
}

impl Guarded {
    fn new(arena: &mut Arena) -> Result<Self> {
        let len = 2 * u64::from(M * N);
        let whole = arena.persistent(len + 2 * PAGE, PAGE)?;
        Ok(Self {
            whole,
            body: whole.subspan(PAGE, len)?,
        })
    }

    fn reset(self, s: &mut Session) -> Result<()> {
        s.upload(self.whole, &vec![POISON; self.whole.bytes() as usize])
    }

    fn verify(self, s: &mut Session, label: &str, expected: &[u8]) -> Result<()> {
        let data = s.download(self.whole)?;
        check_guarded(label, &data, expected)
    }
}

fn check_guarded(label: &str, data: &[u8], expected: &[u8]) -> Result<()> {
    let start = PAGE as usize;
    let end = start + expected.len();
    if data.len() != end + start
        || data[..start]
            .iter()
            .chain(&data[end..])
            .any(|&x| x != POISON)
    {
        return Err(format!("{label} guard changed").into());
    }
    if let Some(i) = data[start..end]
        .iter()
        .zip(expected)
        .position(|(a, b)| a != b)
    {
        return Err(format!(
            "{label} byte {i} got {:#04x}, expected {:#04x}",
            data[start + i],
            expected[i]
        )
        .into());
    }
    Ok(())
}

struct Buffers {
    a: Span,
    b: Span,
    x: Guarded,
    y: Guarded,
    w: Span,
    z: Guarded,
    independent: Span,
}

impl Buffers {
    fn new(hbm: Span, sram: Option<Span>) -> Result<Self> {
        let mut h = Arena::hbm(hbm.address(), hbm.bytes())?;
        let a = h.persistent(u64::from(M * K * 2), PAGE)?;
        let b = h.persistent(u64::from(K * N * 2), PAGE)?;
        let w = h.persistent(u64::from(N * N * 2), PAGE)?;
        let independent = h.persistent(u64::from(M * N * 2), PAGE)?;
        let z = Guarded::new(&mut h)?;
        let mut scratch;
        let intermediate = if let Some(span) = sram {
            scratch = Arena::sram(span.bytes())?;
            if scratch.backing() != span {
                return Err("unexpected SRAM mapping".into());
            }
            &mut scratch
        } else {
            &mut h
        };
        let x = Guarded::new(intermediate)?;
        let y = Guarded::new(intermediate)?;
        if let Some(s) = sram {
            let mirror = s.subspan(0, hbm.bytes())?;
            if hbm.address() as u32 != mirror.address() as u32
                || !mirror.contains(x.whole)
                || !mirror.contains(y.whole)
            {
                return Err("TPC operands outside paired windows".into());
            }
        }
        Ok(Self {
            a,
            b,
            x,
            y,
            w,
            z,
            independent,
        })
    }

    fn gemms(&self) -> Result<[Gemm; 2]> {
        let view = |s: Span, width| Bf16Matrix::new(s.address(), s.bytes(), width);
        Ok([
            Gemm::bf16(
                M,
                K,
                N,
                view(self.a, K),
                view(self.b, N),
                view(self.x.body, N),
            )?,
            Gemm::bf16(
                M,
                N,
                N,
                view(self.y.body, N),
                view(self.w, N),
                view(self.z.body, N),
            )?,
        ])
    }

    fn reset(&self, s: &mut Session) -> Result<()> {
        for output in [self.x, self.y, self.z] {
            output.reset(s)?;
        }
        Ok(())
    }

    fn verify(&self, s: &mut Session, r: &Reference) -> Result<()> {
        self.x.verify(s, "producer", &r.x)?;
        self.y.verify(s, "add", &r.y)?;
        self.z.verify(s, "consumer", &r.z)?;
        if s.download(self.a)? != r.a {
            return Err("chain input changed".into());
        }
        Ok(())
    }
}

// Each column combines different signed lanes. Odd inputs of magnitude
// <=15, coefficients 1 and -2 and even biases keep all three results
// nonzero exact integers of magnitude <=147. No host rounding ambiguity.
fn lanes(k: usize, col: usize) -> (usize, usize) {
    ((col * 653 + 7) % k, (col * 283 + k / 2 + 148) % k)
}

fn bf16(value: i16) -> u16 {
    (f32::from(value).to_bits() >> 16) as u16
}

fn values(data: &[i16]) -> Vec<u8> {
    data.iter().flat_map(|&v| bf16(v).to_le_bytes()).collect()
}

fn weights(k: u32) -> Vec<u8> {
    let mut data = vec![0; (k * N * 2) as usize];
    for col in 0..N as usize {
        let (plus, minus) = lanes(k as usize, col);
        for (i, factor) in [(plus, 1), (minus, -2)] {
            let byte = (i * N as usize + col) * 2;
            data[byte..byte + 2].copy_from_slice(&bf16(factor).to_le_bytes());
        }
    }
    data
}

fn product(a: &[i16], k: u32) -> Vec<i16> {
    a.chunks_exact(k as usize)
        .flat_map(|row| {
            (0..N as usize).map(move |col| {
                let (plus, minus) = lanes(row.len(), col);
                row[plus] - 2 * row[minus]
            })
        })
        .collect()
}

struct Reference {
    a: Vec<u8>,
    x: Vec<u8>,
    y: Vec<u8>,
    z: Vec<u8>,
}

impl Reference {
    fn new(iteration: usize, bias: i16) -> Self {
        let mut seed = 0x46ac_98d1u32 ^ iteration as u32;
        let a: Vec<i16> = (0..M * K)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                2 * (seed & 15) as i16 - 15
            })
            .collect();
        let x = product(&a, K);
        let y: Vec<_> = x.iter().map(|&v| v + bias).collect();
        let z = product(&y, N);
        Self {
            a: values(&a),
            x: values(&x),
            y: values(&y),
            z: values(&z),
        }
    }
}

fn add_launch(
    kernel: &Authenticated<'_>,
    owned: &[Span],
    code: Span,
    views: [Span; 2],
    bias: i16,
    cache: Cache,
) -> Result<Launch> {
    let [src, dst] = views.map(|v| Tensor::dense(v, &[128, ROWS]));
    Ok(kernel.launch(
        owned,
        code,
        &[src?, dst?],
        &[u32::from(bf16(bias))],
        IndexSpace {
            base: [0; 5],
            grid: [1, ROWS, 1, 1, 1],
            box_size: [1, 16, 1, 1, 1],
            first_tpc: 0,
        },
        cache,
    )?)
}

struct Prepared {
    host: [Job; 3],
    device: MmeTpcMme,
}

impl Session {
    fn chain_mme_page(&mut self, page: u64, plan: &Gemm) -> Result<Job> {
        if plan.tile_count() != 1 {
            return Err("expected a single MME tile".into());
        }
        let mut program = Vec::new();
        for engine in 0..2 {
            program.extend(packets::mme_program(
                plan.descriptor(0, engine, 0)?.words(),
            )?);
        }
        self.put_page(
            page,
            Group::Mme,
            &program,
            &packets::mme_context(CMD_COMMIT),
            &packets::mme_ecb(736, true)?,
        )
    }

    pub(super) fn tpc_page(&mut self, page: u64, launch: &Launch) -> Result<Job> {
        let size = u32::try_from(std::mem::size_of_val(launch.program()))?;
        self.put_page(
            page,
            Group::Tpc,
            launch.program(),
            launch.context(),
            &packets::tpc_ecb(size)?,
        )
    }

    pub(in crate::runtime) fn ordered(&mut self, chain: &MmeTpcMme) -> Result<Timing> {
        if !self.shared_span()?.contains(chain.image().0) || self.compute.state.sos_num <= 1 {
            return Err("invalid command mapping or completion depth".into());
        }
        let mut ccb = self.compute.builder()?;
        chain.enqueue(
            &mut ccb,
            self.compute.info.index,
            self.compute.completion(),
            [self.mme.num_completions, self.tpc.num_completions],
        )?;
        self.compute.submit(&self.dev, ccb, 1)
    }

    pub(in crate::runtime) fn chain(&mut self, kernel: &Authenticated<'_>) -> Result<()> {
        let pool = self
            .dev
            .allocate(c"global_hbm", (1 << 32) + DATA_WINDOW, PAGE)?;
        let hbm = Arena::hbm(pool.info.device_address, pool.bytes)?.backing();
        let shared = self.shared_span()?;
        if !Span::disjoint(&[shared, hbm, self.hbm, self.sram])
            || self.mme.num_completions != 4
            || self.tpc.num_completions != 24
        {
            return Err("unexpected allocations or cluster completion counts".into());
        }
        self.hbm = paired_window(hbm, self.sram)?;
        let mut arena = Arena::hbm(shared.address(), shared.bytes())?;
        arena.persistent(COMMAND_PAGES * PAGE, PAGE)?;
        let code = arena.persistent(KERNEL_BYTES, KERNEL_BYTES)?;
        let image = kernel.image();
        self.upload(code, &image)?;
        if self.download(code)? != image {
            return Err("kernel prefetch image mismatch".into());
        }
        for (label, placement) in [("HBM", None), ("SRAM", Some(self.sram))] {
            let buffers = Buffers::new(self.hbm, placement)?;
            self.chain_trials(label, kernel, code, &buffers)?;
        }
        if self.download(code)? != image {
            return Err("kernel image modified".into());
        }
        let counts = [
            self.compute.state.current_value,
            self.tx.state.current_value,
            self.rx.state.current_value,
        ];
        // Both placements plus one kernel upload and two readbacks.
        if counts != [2 * COMPUTE, 2 * TX + 1, 2 * RX + 2] {
            return Err("unexpected final chain completion counts".into());
        }
        println!(
            "PASS chain totals compute={} TX={} RX={} code intact",
            counts[0], counts[1], counts[2]
        );
        Ok(())
    }

    fn chain_trials(
        &mut self,
        label: &str,
        kernel: &Authenticated<'_>,
        code: Span,
        buffers: &Buffers,
    ) -> Result<()> {
        let shared = self.shared_span()?;
        let owned = [shared, self.hbm, self.sram];
        let tx = self.tx.state.current_value;
        let rx = self.rx.state.current_value;
        let [first, last] = buffers.gemms()?;
        let b = weights(K);
        let w = weights(N);
        self.upload(buffers.b, &b)?;
        self.upload(buffers.w, &w)?;
        let start = self.compute.state.current_value;
        let producer = self.chain_mme_page(0, &first)?;
        let consumer = self.chain_mme_page(1, &last)?;
        let control = |cache| {
            add_launch(
                kernel,
                &owned,
                code,
                [buffers.independent, buffers.y.body],
                BIASES[0],
                cache,
            )
        };
        let cold = self.tpc_page(2, &control(Cache::Prefetch)?)?;
        let independent = self.tpc_page(3, &control(Cache::Resident)?)?;
        let mut cases = Vec::new();
        for (i, bias) in BIASES.into_iter().enumerate() {
            let tpc = add_launch(
                kernel,
                &owned,
                code,
                [buffers.x.body, buffers.y.body],
                bias,
                Cache::Resident,
            )?;
            let add = self.tpc_page(4 + i as u64, &tpc)?;
            let commands = shared.subspan(PAGE * (6 + 2 * i as u64), MmeTpcMme::COMMAND_BYTES)?;
            let device = MmeTpcMme::new(&owned, commands, &first, &tpc, &last)?;
            let (span, bytes) = device.image();
            self.upload(span, bytes)?;
            if self.download(span)? != bytes {
                return Err("chain command image mismatch".into());
            }
            cases.push(Prepared {
                host: [producer, add, consumer],
                device,
            });
        }

        // Exercise the authenticated kernel alone, then an independent
        // MME/TPC pair. The latter must consume a different source.
        let control_input = Reference::new(100, BIASES[0]);
        let other = Reference::new(101, BIASES[0]);
        self.upload(buffers.independent, &control_input.x)?;
        self.upload(buffers.a, &other.a)?;
        buffers.reset(self)?;
        eprintln!("checking {label} BF16 add prefetch and partial box");
        self.execute(&[cold])?;
        buffers.y.verify(self, "prefetch", &control_input.y)?;
        buffers.reset(self)?;
        let control = self.execute(&[producer, independent])?;
        buffers.x.verify(self, "independent MME", &other.x)?;
        buffers
            .y
            .verify(self, "independent TPC", &control_input.y)?;
        if self.download(buffers.z.whole)?.iter().any(|&v| v != POISON) {
            return Err("independent pair touched final output".into());
        }
        println!(
            "PASS {label} independent pair exact + guards, {:.3} us submit+drain",
            control.drained.as_secs_f64() * 1e6
        );

        let mut independent_times = Vec::new();
        let mut host = Vec::new();
        let mut device = Vec::new();
        let mut gaps = Vec::new();
        let mut doorbells = Vec::new();
        // Two untimed warm-up pairs, then matched AB/BA trials. Change the
        // source every pair, alternate each bias across both orderings.
        for i in 0..SAMPLES + 2 {
            let which = (i / 2) % 2;
            let reference = Reference::new(i, BIASES[which]);
            let trial = &cases[which];
            self.upload(buffers.a, &reference.a)?;
            for ordered in [i % 2 == 1, i % 2 == 0] {
                buffers.reset(self)?;
                if i < 2 {
                    eprintln!("checking {label} chain, device ordered={ordered}");
                }
                if ordered {
                    let t = self.ordered(&trial.device)?;
                    if i >= 2 {
                        device.push(t.drained);
                        doorbells.push(t.doorbell);
                    }
                } else {
                    let [a, b, c] = trial.host;
                    let t0 = self.execute(&[a])?;
                    let t1 = self.execute(&[b])?;
                    let t2 = self.execute(&[c])?;
                    if i >= 2 {
                        host.push(t2.completed - t0.submitted);
                        gaps.push((t1.submitted - t0.completed) + (t2.submitted - t1.completed));
                    }
                }
                buffers.verify(self, &reference)?;
            }
            // Independent control with the same A. On the SRAM run this
            // also changes the high and low source words in both directions.
            buffers.reset(self)?;
            let t = self.execute(&[producer, independent])?;
            if i >= 2 {
                independent_times.push(t.drained);
            }
            buffers
                .x
                .verify(self, "independent producer", &reference.x)?;
            buffers
                .y
                .verify(self, "independent add", &control_input.y)?;
            if self.download(buffers.z.whole)?.iter().any(|&v| v != POISON) {
                return Err("independent control touched final output".into());
            }
        }
        // Prefetch + independent pair, then three host drains and one
        // device drain plus one independent control per matched pair.
        if self.compute.state.current_value != start + COMPUTE
            || self.download(buffers.b)? != b
            || self.download(buffers.w)? != w
            || self.download(buffers.independent)? != control_input.x
        {
            return Err("chain completion count or read-only buffer changed".into());
        }
        for case in cases {
            let (span, bytes) = case.device.image();
            if self.download(span)? != bytes {
                return Err("chain command image changed".into());
            }
        }
        // These fixture transfers each fit one staging buffer. TX has two
        // weights, eight command images, two inputs and six guard resets,
        // then a fresh input and nine resets per pair. RX has eight command
        // checks, four control reads and five final immutable-buffer checks,
        // plus four reads per chain and three per independent control.
        if self.tx.state.current_value != tx + TX || self.rx.state.current_value != rx + RX {
            return Err("chain staging completion count mismatch".into());
        }
        report_distribution("host-fenced chain (3 submits, 2 handoffs)", host);
        report_distribution("host handoffs combined", gaps);
        report_distribution("device-ordered chain (1 submit, 0 handoffs)", device);
        report_distribution("device-ordered doorbell", doorbells);
        report_distribution(
            "independent MME + TPC control (1 submit)",
            independent_times,
        );
        println!(
            "PASS {label} chain exact + guards CG+{COMPUTE} TX+{TX} RX+{RX} compute={} tx={} rx={} device timestamps unavailable",
            self.compute.state.current_value,
            self.tx.state.current_value,
            self.rx.state.current_value
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(data: &[u8], i: usize) -> f32 {
        f32::from_le_bytes([0, 0, data[2 * i], data[2 * i + 1]])
    }

    #[test]
    fn all_mixed_address_words_stay_within_the_exclusive_test() {
        let sram = Arena::sram(SRAM_BYTES).unwrap().backing();
        for addr in [0x1001_6000_5a00_2000, 0x1001_6000_ff00_0000] {
            let pool = Arena::hbm(addr, (1 << 32) + DATA_WINDOW).unwrap().backing();
            let hbm = paired_window(pool, sram).unwrap();
            assert!(pool.contains(hbm));
            assert!(paired_window(pool.subspan(0, DATA_WINDOW).unwrap(), sram).is_err());
            for placement in [None, Some(sram)] {
                let b = Buffers::new(hbm, placement).unwrap();
                for slot in [b.independent, b.x.body, b.y.body] {
                    for space in [sram, hbm] {
                        let addr =
                            (space.address() & !0xffff_ffff) | u64::from(slot.address() as u32);
                        let target = space.subspan(addr - space.address(), slot.bytes()).unwrap();
                        assert!(space.contains(target));
                    }
                }
            }
        }
    }

    #[test]
    fn guarded_reference_detects_wrong_source_bias_and_short_tail() {
        let r = Reference::new(3, BIASES[0]);
        let changed = Reference::new(4, BIASES[0]);
        let other = Reference::new(3, BIASES[1]);
        assert_ne!(r.a, changed.a);
        assert_ne!(r.x, changed.x);
        assert_ne!(r.y, changed.y);
        assert_ne!(r.z, changed.z);
        assert_eq!(r.x, other.x);
        assert_ne!(r.y, other.y);
        assert_ne!(r.z, other.z);
        let p = PAGE as usize;
        let mut data = vec![POISON; p * 2 + r.y.len()];
        data[p..p + r.y.len()].copy_from_slice(&r.y);
        check_guarded("Y", &data, &r.y).unwrap();
        assert!(check_guarded("Y", &data, &other.y).is_err());
        for i in [
            0,
            p - 1,
            p,
            p + r.y.len() - 1,
            p + r.y.len(),
            data.len() - 1,
        ] {
            data[i] ^= 1;
            assert!(check_guarded("Y", &data, &r.y).is_err());
            data[i] ^= 1;
        }
    }

    #[test]
    fn independent_dot_products_match_both_wire_matrices() {
        let first = weights(K);
        let second = weights(N);
        let r = Reference::new(17, BIASES[1]);
        let n = N as usize;
        for row in [0, 1, M as usize - 1] {
            for col in [0, 127, 255, 511, 512, n - 1] {
                let dot = |input: &[u8], matrix: &[u8], k: usize| {
                    (0..k)
                        .map(|i| read(input, row * k + i) * read(matrix, i * n + col))
                        .sum::<f32>()
                };
                let i = row * n + col;
                assert_eq!(read(&r.x, i), dot(&r.a, &first, K as usize));
                assert_eq!(read(&r.y, i), read(&r.x, i) + f32::from(BIASES[1]));
                assert_eq!(read(&r.z, i), dot(&r.y, &second, n));
            }
        }
    }
}
