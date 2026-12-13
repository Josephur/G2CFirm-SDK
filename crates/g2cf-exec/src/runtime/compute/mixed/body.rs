// SPDX-License-Identifier: MIT OR Apache-2.0
//! Qualification data. Each step writes a distinct guarded MME result and
//! a distinct guarded TPC result. The scheduler ABI knows neither workload.
use super::*;
use crate::tpc::{self, Authenticated};
use g2cf_mme_desc::K;
use g2cf_proto::tpc_indirect::{PatchList, Tensor};

const HEIGHT: u32 = 24;
const TPC_BYTES: u64 = HEIGHT as u64 * 256;
const STRIDE: u64 = 8192;
pub(super) const PAD: u64 = 128;
const SCALAR: u32 = 0x3f80;

pub(super) struct Body {
    shared: Span,
    mme: Span,
    patch: Span,
    trigger: Span,
    code: Span,
    a: Span,
    b: Span,
    c: Span,
    x: Span,
    y: Span,
    golden: Golden,
    programs: Vec<u8>,
    stride: u64,
    patch_image: Vec<u8>,
    source: Vec<u8>,
    expected: Vec<u8>,
}

fn window(span: Span) -> Window {
    Window {
        base: span.address(),
        bytes: span.bytes() as u32,
        alignment: 128,
    }
}

fn vector(data: &mut [u8], value: u32) {
    let bits = ((value as f32).to_bits() >> 16) as u16;
    data.copy_from_slice(&bits.to_le_bytes());
}

fn operands(x: Span, y: Span, n: u64) -> Result<[tpc::Tensor; 2]> {
    let tensor = |s: Span| -> Result<tpc::Tensor> {
        Ok(tpc::Tensor::dense(
            s.subspan(n * STRIDE + PAD, TPC_BYTES)?,
            &[128, HEIGHT],
        )?)
    };
    Ok([tensor(x)?, tensor(y)?])
}

impl Body {
    pub(super) fn stage(
        arena: &mut Arena,
        io: &mut Mailbox<'_>,
        kernel: &Authenticated<'_>,
        typed: bool,
    ) -> Result<Self> {
        let shared = arena.backing();
        let slots = u64::from(abi::SLOTS);
        let mme = arena.persistent(slots * PAGE, PAGE)?;
        let patch = arena.persistent(PAGE, PAGE)?;
        let trigger = arena.persistent(PAGE, PAGE)?;
        let code = arena.persistent(tpc::KERNEL_BYTES, tpc::KERNEL_BYTES)?;
        let a = arena.persistent(slots * 2 * u64::from(K), PAGE)?;
        let b = arena.persistent(2 * u64::from(K) * u64::from(N), PAGE)?;
        let c = arena.persistent(slots * PAGE, PAGE)?;
        let stride = if typed { typed::STRIDE } else { STRIDE };
        let x = arena.persistent(slots * stride, PAGE)?;
        let y = arena.persistent(slots * stride, PAGE)?;
        let golden = Golden::new(Input::Bf16);
        let mut programs = Vec::new();
        let mut source = vec![POISON; x.bytes() as usize];
        let mut expected = source.clone();
        for n in 0..slots {
            let row = a.subspan(n * 2 * u64::from(K), 2 * u64::from(K))?;
            let dst = c.subspan(n * PAGE + PAD, GUARD)?;
            let gemm = Gemm::new(1, Input::Bf16, row.address(), b.address(), dst.address())?;
            if gemm.tile_count() != 1 {
                return Err("expected a single two-engine tile".into());
            }
            let mut program = Vec::new();
            for engine in 0..2 {
                program.extend(packets::mme_program(
                    gemm.descriptor(0, engine, 0)?.words(),
                )?);
            }
            let page = mme.subspan(n * PAGE, PAGE)?;
            let (_, image) = pack(
                page,
                Group::Mme,
                4,
                &program,
                &packets::mme_context(CMD_COMMIT),
                &packets::mme_ecb(736, true)?,
            )?;
            programs.extend(image);
            if typed {
                typed::fill(n, &mut source, &mut expected);
                continue;
            }
            // Validate the same complete launch contract at every possible
            // address. Only the authenticated, lookup-free scalar add is used.
            kernel.launch(
                &[shared],
                code,
                &operands(x, y, n)?,
                &[SCALAR],
                tpc::IndexSpace {
                    base: [0; 5],
                    grid: [1, HEIGHT, 1, 1, 1],
                    box_size: [1; 5],
                    first_tpc: 0,
                },
                tpc::Cache::Prefetch,
            )?;
            for i in 0..TPC_BYTES / 2 {
                let at = (n * STRIDE + PAD + 2 * i) as usize;
                let value = ((17 * n + i + 3 * (i / 128)) % 127) as u32;
                vector(&mut source[at..at + 2], value);
                vector(&mut expected[at..at + 2], value + 1);
            }
        }
        io.put(mme, &programs)?;
        io.put(trigger, &bytes(&packets::tpc_ecb(272)?))?;
        io.put(code, &kernel.image())?;
        io.put(a, &golden.a[..a.bytes() as usize])?;
        io.put(b, &golden.b)?;
        io.put(x, &source)?;
        if io.get(mme)? != programs || io.get(code)? != kernel.image() {
            return Err("mixed command page or kernel readback".into());
        }
        Ok(Self {
            shared,
            mme,
            patch,
            trigger,
            code,
            a,
            b,
            c,
            x,
            y,
            golden,
            programs,
            stride,
            patch_image: vec![0; PAGE as usize],
            source,
            expected,
        })
    }

    fn legacy(&self, seq: u32, case: Case, pool: Span) -> Result<Vec<u8>> {
        let [x, y] = operands(self.x, self.y, 0)?;
        let tensors = [
            Tensor {
                base: x.buffer.address(),
                slot: 0,
                size: x.size,
            },
            Tensor {
                base: y.buffer.address(),
                slot: 1,
                size: y.size,
            },
        ];
        let list = PatchList {
            completion: Some(ID + 1),
            grid: [1; 5],
            split: 1,
            ecb: self.trigger.address() as u32,
            hbm: window(pool),
            sram: Window::default(),
            code: window(self.code),
            tensors: &tensors,
        };
        let mut strides = [0; 16];
        strides[..2].fill(STRIDE as u32);
        let image = list
            .encode_series(seq, case.limit, SCALAR, strides)
            .map_err(|e| e.to_string())?;
        Ok(bytes(&image))
    }

    pub(super) fn prepare(
        &mut self,
        io: &mut Mailbox<'_>,
        engines: &mut [tpc_live::Engine],
        seq: u32,
        case: Case,
        variant: Option<typed::Variant<'_>>,
    ) -> Result<wire::Mixed> {
        let pool = self.shared.subspan(
            self.x.address() - self.shared.address(),
            self.x.bytes() + self.y.bytes(),
        )?;
        if !pool.contains(self.y) {
            return Err("TPC backing window is not contiguous".into());
        }
        let ecb = self.trigger.address() as u32;
        self.patch_image = match variant {
            Some(v) => v.page(seq, case.limit, pool, self.code, ecb, [self.x, self.y])?,
            None => self.legacy(seq, case, pool)?,
        };
        self.patch_image.resize(PAGE as usize, 0);
        io.put(self.patch, &self.patch_image)?;
        self.check_pages(io)?;
        for out in [self.c, self.y] {
            io.put(out, &vec![POISON; out.bytes() as usize])?;
        }
        let cfg = [
            self.patch.address() as u32,
            pool.address() as u32,
            (pool.address() >> 32) as u32,
            pool.bytes() as u32,
        ];
        tpc_live::publish(engines, &cfg, seq)?;
        Ok(wire::Mixed {
            step: case.step(),
            mme_page: self.mme.address(),
            mme_stride: PAGE as u32,
            tpc_ecb: ecb,
            mme_sob: ID,
            tpc_sob: ID + 1,
            receipt: ID + 4,
            monitor: sync::MON,
            shared_base: self.shared.address(),
            shared_bytes: self.shared.bytes() as u32,
            sob_first: ID,
            sob_count: 8,
            mon_first: sync::MON,
            mon_count: 24,
            quota: case.quota,
            ci_policy: case.policy,
        })
    }

    fn check_pages(&self, io: &mut Mailbox<'_>) -> Result<()> {
        let mut ecb = bytes(&packets::tpc_ecb(272)?);
        ecb.resize(PAGE as usize, 0);
        if io.get(self.trigger)? != ecb || io.get(self.patch)? != self.patch_image {
            return Err("changed TPC trigger or descriptor page".into());
        }
        Ok(())
    }

    pub(super) fn verify(&self, io: &mut Mailbox<'_>, steps: u32) -> Result<()> {
        self.check_pages(io)?;
        let mut c = vec![POISON; self.c.bytes() as usize];
        for i in 0..steps as usize {
            let off = i * PAGE as usize + PAD as usize;
            let row = i * GUARD as usize;
            c[off..off + GUARD as usize].copy_from_slice(&self.golden.c[row..row + GUARD as usize]);
        }
        let mut y = self.expected.clone();
        y[steps as usize * self.stride as usize..].fill(POISON);
        for (kind, span, want) in [("MME", self.c, &c), ("TPC", self.y, &y)] {
            let got = io.get(span)?;
            if let Some(i) = got.iter().zip(want).position(|(a, b)| a != b) {
                return Err(format!(
                    "{kind} output or guard at byte {i} got {:#04x}, expected {:#04x}",
                    got[i], want[i]
                )
                .into());
            }
        }
        Ok(())
    }

    pub(super) fn verify_immutable(
        &self,
        io: &mut Mailbox<'_>,
        kernel: &Authenticated<'_>,
    ) -> Result<()> {
        if io.get(self.code)? != kernel.image()
            || io.get(self.mme)? != self.programs
            || io.get(self.a)? != self.golden.a[..self.a.bytes() as usize]
            || io.get(self.b)? != self.golden.b
            || io.get(self.x)? != self.source
        {
            return Err("changed immutable mixed program or input".into());
        }
        Ok(())
    }
}
