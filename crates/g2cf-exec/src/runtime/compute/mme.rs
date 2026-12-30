// SPDX-License-Identifier: MIT OR Apache-2.0
//! Synchronous, descriptor-driven Mode 3 for the contiguous two-engine Gemm.
use super::*;
use crate::packets::train::{MAX_WDS, Train};
use g2cf_mme_desc::K;
use g2cf_proto::mme_indirect::*;
mod fixture;
mod sram_b;
mod v1;
pub use sram_b::{compact_sram_b_check, compact_sram_b_offline};
pub(in crate::runtime) mod pair;
pub use fixture::mme_check;
pub use v1::{mme_v1_check, mme_v1_offline, mme_v1_preflight};
use pair::Pair;

pub(in crate::runtime) const CURRENT: &str =
    "ea2502fe92eb28deb6eb275d5452bf463209eed1b05de97644c40f94a73a2269";
pub(in crate::runtime) const LEGACY: &str =
    "c604f7051c1fbda8b978aef7b4473907ab240d7c5ebab0736779c8cdf604c70a";

/// Explicit wire format. Compact never silently falls back to 32-byte slots.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MmeLayout {
    Compact,
    Original,
}

impl MmeLayout {
    pub(in crate::runtime) fn pins(self) -> &'static [&'static str] {
        match self {
            Self::Compact => &[CURRENT],
            Self::Original => &[CURRENT, LEGACY],
        }
    }
}

/// Contiguous row-major data, K and N from g2cf-mme-desc. Each route
/// owns a full template in A and C, including empty and unused rows.
pub struct MmeTrain<'a> {
    /// Allocated height per slot (1..=16).
    pub rows: u32,
    /// Exclusive slot ends and input formats. Bias may change between
    /// runs, element width must be uniform across the train.
    pub runs: &'a [(u32, Input)],
    /// 1..=64 routes. A zero word requests a null completion.
    pub routes: &'a [G2cfMmeCompactSlot],
    /// [slots, rows, K] in the declared input representation.
    pub a: &'a [u8],
    /// [matrices, K, N], 1..=64 matrices with no padding.
    pub b: &'a [u8],
}

/// Checked BF16 output of a single train, after both engines restored mode 0.
pub struct MmeOutput {
    /// [slots, rows, N], little endian. Unused bytes retain 0xa5.
    pub c: Vec<u8>,
    /// Per-engine deltas, identical on both cores.
    pub patched: u32,
    pub skipped: u32,
}

/// Check the selected override and pinned libraries without opening a device.
pub fn mme_preflight(layout: MmeLayout) -> Result<()> {
    validate_environment(Images::Mme(layout))?;
    check_libraries()
}

/// Acquire one exclusive SCAL session, execute the requested train and drain.
/// The caller must already hold a gaudi-card lease and set the private override.
pub fn mme_train(layout: MmeLayout, request: &MmeTrain<'_>) -> Result<MmeOutput> {
    request.validate()?;
    with_images(Images::Mme(layout), |s| {
        let mut pair = Pair::open(&s.dev, layout)?;
        let plan = request.prepare(s, layout, None)?;
        pair.configured(plan.cfg, |pair, before| {
            plan.launch(s, 1)?;
            plan.verify(pair, before, 1)?;
            plan.output(s, request)
        })
    })
}

fn fault(code: u32) -> String {
    format!("invalid MME publication, fault {code}")
}

struct Plan {
    train: Train,
    cfg: G2cfMmeCtrlV1,
    guarded: Span,
    active: u32,
}

impl MmeTrain<'_> {
    fn validate(&self) -> Result<()> {
        let slots = self.routes.len();
        if !(1..=MAX_WDS).contains(&slots)
            || !(1..=16).contains(&self.rows)
            || self.runs.is_empty()
            || self.runs.len() > slots
        {
            return Err("invalid MME train dimensions".into());
        }
        let width = self.runs[0].1.bytes() as usize;
        let stride = (K * N) as usize * width;
        if self.a.len() != slots * self.rows as usize * K as usize * width
            || !self.b.len().is_multiple_of(stride)
            || !(1..=64).contains(&(self.b.len() / stride))
            || self
                .runs
                .iter()
                .any(|(_, input)| input.bytes() as usize != width)
        {
            return Err("MME matrix bank, precision or A extent mismatch".into());
        }
        Ok(())
    }

    fn bind(
        &self,
        layout: MmeLayout,
        a: Span,
        b: Span,
        c: Span,
        table: Span,
    ) -> Result<(Vec<Gemm>, G2cfMmeCtrlV1, Vec<u8>)> {
        self.validate()?;
        let width = self.runs[0].1.bytes();
        let stride = K * N * width;
        let slots = self.routes.len() as u32;
        let count = self.b.len() as u32 / stride;
        if a.bytes() != self.a.len() as u64
            || b.bytes() != self.b.len() as u64
            || c.bytes() != u64::from(slots * self.rows * N * 2)
            || !Span::disjoint(&[a, b, c, table])
        {
            return Err("invalid MME backing allocations".into());
        }
        let mut runs = Vec::new();
        for &(end, input) in self.runs {
            let (flags, fp8_bias) = match input {
                Input::Bf16 => (0, 0),
                Input::Fp8_143 { bias_a, bias_b } => (
                    COMPACT_FP8,
                    fp8_143_bias(bias_a.into(), bias_b.into(), 0).map_err(fault)?,
                ),
            };
            runs.push(G2cfMmeCompactRun {
                b: [b.address(); 2],
                end,
                count,
                stride_bytes: stride,
                k: K,
                n: N,
                max_rows: self.rows,
                flags,
                fp8_bias,
                reserved: [0; 4],
            });
        }
        validate_compact_runs(&runs, slots).map_err(fault)?;
        let mut bytes = Vec::new();
        let mut experts = Vec::new();
        let mut flags = CTRL_FLAG_RESET_ON_DISPATCH_ECB;
        match layout {
            MmeLayout::Compact => {
                flags |= CTRL_FLAG_COMPACT_BUCKETS;
                for run in &runs {
                    bytes.extend(run.to_le_bytes());
                }
            }
            MmeLayout::Original => {
                for id in 0..count {
                    let expert = G2cfMmeExpertV2 {
                        a: [a.address(); 2],
                        b: [b.address() + u64::from(id * stride); 2],
                        c: [c.address(); 2],
                        k: K,
                        n: N,
                        capacity: slots * self.rows,
                        flags: runs[0].flags,
                    };
                    validate_expert_v2(&expert).map_err(fault)?;
                    experts.push(expert);
                    bytes.extend(expert.to_le_bytes());
                }
            }
        }
        let base = table.address();
        let cfg = G2cfMmeCtrlV1 {
            mode: MODE_BUCKET_V2,
            flags,
            table_hbm_addr_lo: base as u32,
            table_hbm_addr_hi: (base >> 32) as u32,
            table_entries: bytes.len() as u32 / 64,
            router_hbm_off: (base as u32 & G2CF_HBM_WINDOW_MASK) + bytes.len() as u32,
            router_entries: slots,
            ..Default::default()
        };
        validate_ctrl_config(&cfg).map_err(fault)?;
        let mut plans = Vec::new();
        // Force a neutral static bias. Non-default scales must come from
        // the firmware's FP8_BIAS write, never from a pre-scaled descriptor.
        let template = if width == 2 {
            Input::Bf16
        } else {
            Input::Fp8_143 {
                bias_a: 7,
                bias_b: 7,
            }
        };
        for run in &runs {
            for index in plans.len() as u32..run.end {
                let route = self.routes[index as usize];
                route.validate(run).map_err(fault)?;
                let row = index * self.rows;
                let src = a.address() + u64::from(row * K * width);
                let dst = c.address() + u64::from(row * N * 2);
                run.validate_template([src; 2], [dst; 2], self.rows)
                    .map_err(fault)?;
                plans.push(Gemm::new(self.rows, template, src, b.address(), dst)?);
                match layout {
                    MmeLayout::Compact => bytes.extend(route.to_le_bytes()),
                    MmeLayout::Original => {
                        let slot = if route.m_rows == 0 {
                            G2cfMmeSlotV2::default()
                        } else {
                            G2cfMmeSlotV2 {
                                expert_id: route.expert_id.into(),
                                a_row_off: row,
                                c_row_off: row,
                                m_rows: route.m_rows.into(),
                                fp8_bias: run.fp8_bias,
                                ..Default::default()
                            }
                        };
                        validate_slot_v2(&slot, &experts, self.rows).map_err(fault)?;
                        bytes.extend(slot.to_le_bytes());
                    }
                }
            }
        }
        table.subspan(0, bytes.len() as u64)?;
        Ok((plans, cfg, bytes))
    }

    fn prepare(
        &self,
        s: &mut Session,
        layout: MmeLayout,
        timestamps: Option<Span>,
    ) -> Result<Plan> {
        self.validate()?;
        let mut data = Arena::hbm(s.hbm.address(), s.hbm.bytes())?;
        let a = data.persistent(self.a.len() as u64, PAGE)?;
        let b = data.persistent(self.b.len() as u64, PAGE)?;
        let len = self.routes.len() as u64 * u64::from(self.rows) * GUARD;
        let guarded = data.persistent(len + 2 * GUARD, PAGE)?;
        let c = guarded.subspan(GUARD, len)?;
        let shared = s.shared_span()?;
        let commands = shared.subspan(0, 32 * PAGE)?;
        let table = shared.subspan(32 * PAGE, 2 * PAGE)?;
        let (plans, cfg, bytes) = self.bind(layout, a, b, c, table)?;
        let train = Train::new(commands, &plans, timestamps)?;
        for (span, src) in [(commands, train.image.as_slice()), (table, &bytes)] {
            let dst = span.subspan(0, src.len() as u64)?;
            s.upload(dst, src)?;
            if s.download(dst)? != src {
                return Err("MME command or route readback mismatch".into());
            }
        }
        s.upload(a, self.a)?;
        s.upload(b, self.b)?;
        s.upload(guarded, &vec![POISON; guarded.bytes() as usize])?;
        Ok(Plan {
            train,
            cfg,
            guarded,
            active: self.routes.iter().filter(|r| r.m_rows > 0).count() as u32,
        })
    }
}

impl Plan {
    fn launch(&self, s: &mut Session, count: u32) -> Result<submit::Timing> {
        if count == 0 || count >= s.compute.state.sos_num || s.compute.state.force_order != 1 {
            return Err("MME completion credit exceeded".into());
        }
        let mut ccb = s.compute.builder()?;
        for _ in 0..count {
            self.train.enqueue(
                &mut ccb,
                s.compute.info.index,
                s.compute.completion(),
                s.mme.num_completions,
            )?;
        }
        s.compute.submit(&s.dev, ccb, count)
    }

    fn verify(&self, pair: &Pair, before: [G2cfMmeCtrlV1; 2], trains: u32) -> Result<()> {
        pair::counters(
            before,
            pair.read()?,
            self.cfg.router_entries,
            self.active,
            trains,
        )
    }

    fn output(&self, s: &mut Session, request: &MmeTrain<'_>) -> Result<MmeOutput> {
        let bytes = s.download(self.guarded)?;
        let guard = GUARD as usize;
        let end = bytes.len() - guard;
        let c = &bytes[guard..end];
        if bytes[..guard]
            .iter()
            .chain(&bytes[end..])
            .any(|&v| v != POISON)
        {
            return Err("MME output guard changed".into());
        }
        for (i, (out, route)) in c
            .chunks_exact(request.rows as usize * guard)
            .zip(request.routes)
            .enumerate()
        {
            if out[route.m_rows as usize * guard..]
                .iter()
                .any(|&v| v != POISON)
            {
                return Err(format!("MME unused rows changed in slot {i}").into());
            }
        }
        Ok(MmeOutput {
            c: c.to_vec(),
            patched: self.active,
            skipped: self.cfg.router_entries - self.active,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_publications_bind_the_same_rows_and_selected_bank() {
        let mut arena = Arena::hbm(0x1001_6000_5000_0000, 16 << 20).unwrap();
        let a = arena.persistent(3 * 8 * K as u64, PAGE).unwrap();
        let b = arena.persistent(2 * u64::from(K * N), PAGE).unwrap();
        let c = arena.persistent(3 * 8 * GUARD, PAGE).unwrap();
        let table = arena.persistent(PAGE, PAGE).unwrap();
        let data = vec![0; b.bytes() as usize];
        let x = Input::Fp8_143 {
            bias_a: 7,
            bias_b: 11,
        };
        let y = Input::Fp8_143 {
            bias_a: 3,
            bias_b: 7,
        };
        let word = |expert_id, m_rows| G2cfMmeCompactSlot { expert_id, m_rows };
        let routes = [word(1, 5), word(0, 0), word(0, 8)];
        let bind = |layout, runs: &[(u32, Input)], routes: &[G2cfMmeCompactSlot]| {
            MmeTrain {
                rows: 8,
                runs,
                routes,
                a: &data[..a.bytes() as usize],
                b: &data,
            }
            .bind(layout, a, b, c, table)
        };
        let runs = [(2, x), (3, y)];
        let (plans, cfg, raw) = bind(MmeLayout::Compact, &runs, &routes).unwrap();
        assert_eq!(
            (cfg.mode, cfg.flags, cfg.table_entries, cfg.router_entries),
            (3, 0x102, 2, 3)
        );
        assert_eq!(&raw[128..], &[1, 0, 5, 0, 0, 0, 0, 0, 0, 0, 8, 0]);
        for (i, bias) in [0xb7, 0x73].into_iter().enumerate() {
            let run = G2cfMmeCompactRun::from_le_bytes(&raw[i * 64..]).unwrap();
            assert_eq!((run.fp8_bias, run.end), (bias, runs[i].0));
        }
        for p in plans {
            for engine in 0..2 {
                assert_eq!(
                    p.descriptor(0, engine, 0).unwrap().words()[(0xb298 - 0xb008) / 4],
                    0x77
                );
            }
        }
        let (_, cfg, raw) = bind(MmeLayout::Original, &runs, &routes).unwrap();
        assert_eq!(cfg.flags, CTRL_FLAG_RESET_ON_DISPATCH_ECB);
        assert_eq!(raw.len(), 128 + 3 * 32);
        let slot = G2cfMmeSlotV2::from_le_bytes(&raw[192..]).unwrap();
        assert_eq!(
            (slot.a_row_off, slot.c_row_off, slot.fp8_bias),
            (16, 16, 0x73)
        );
        for layout in [MmeLayout::Compact, MmeLayout::Original] {
            for invalid in [word(1, 0), word(2, 1), word(0, 9)] {
                assert!(bind(layout, &runs, &[invalid, routes[1], routes[2]]).is_err());
            }
            for invalid in [
                [(2, x), (2, y)],
                [(2, x), (4, y)],
                [(0, x), (3, y)],
                [(1, x), (3, Input::Bf16)],
            ] {
                assert!(bind(layout, &invalid, &routes).is_err());
            }
        }
    }
}
