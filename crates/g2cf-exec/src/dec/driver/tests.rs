// SPDX-License-Identifier: MIT OR Apache-2.0
use super::*;
use std::cell::Cell;

struct Mock {
    reg: [u32; 27],
    late: Cell<usize>,
    fault: Option<(usize, u32)>,
    dump: Option<(usize, u32)>,
    busy: bool,
    change: bool,
}

impl Mock {
    fn new() -> Self {
        let mut reg = [0; 27];
        reg[0] = 0x4342_1103;
        Self {
            reg,
            late: Cell::new(0),
            fault: None,
            dump: None,
            busy: false,
            change: false,
        }
    }

    fn run(&mut self, counted: bool) -> Result<CompletionReport> {
        let plan = VcmdPlan::build_probe(
            self.core(),
            DEC_FULL_MASK,
            PinnedSpan::new(0xFFF0_0000_0050_0000, 4096, false)?,
            PinnedSpan::new(0xFFF0_0000_0050_2000, 4096, true)?,
            None,
        )?;
        let mut status = [0u8; 4096];
        let r = if counted {
            run_counted_probe(self, &plan, &mut status, 1000, 3)
        } else {
            run_verified_plan(self, &plan, &mut status, 1000, 3)
        };
        assert_eq!(self.reg[16], 0);
        if r.is_ok() && self.reg[17] == 0 {
            assert!(plan.verify_completion(&status, None, 3, 0, 0).is_err());
        }
        r
    }
}

impl VcmdTransport for Mock {
    fn core(&self) -> DecCore {
        DecCore::new(0).unwrap()
    }
    fn read_vcmd(&self, offset: u16) -> Result<u32> {
        if self.change && self.reg[16] == 0 && offset == vcmd::REG_AXI_STATUS {
            self.late.set(self.late.get() + 1);
            return Ok(((self.late.get() % 2) as u32) << 22);
        }
        if self.change && self.reg[16] == 1 && offset == vcmd::REG_CMDBUF_EXE_ID {
            self.late.set(self.late.get() + 1);
            return Ok((self.late.get() % 2) as u32);
        }
        Ok(self.reg[usize::from(offset / 4)])
    }
    fn write_vcmd(&mut self, offset: u16, value: u32) -> Result<()> {
        self.reg[usize::from(offset / 4)] = match offset {
            vcmd::REG_IRQ_STATUS => 0,
            vcmd::REG_CONTROL if value == vcmd::CTRL_RESET_CORE => 0,
            _ => value,
        };
        Ok(())
    }
    fn wait_interrupt(&mut self, addr: u64, expected: u64, _: u64) -> Result<WaitOutcome> {
        assert_eq!(expected, 1);
        self.reg[3] = 1;
        self.reg[26] = 1;
        let mut data = [0; 28];
        data[..27].copy_from_slice(&self.reg);
        if let Some((i, v)) = self.dump {
            data[i] = v;
        }
        // SAFETY: our only call site uses a 4 KiB page with the target at
        // byte 104 and a trailing zero word reserved for the kernel wait.
        unsafe {
            let start = (addr as *mut u8).sub(VcmdPlan::TARGET_ID_OFFSET);
            for (i, v) in data.into_iter().enumerate() {
                start.add(4 * i).cast::<u32>().write_unaligned(v.to_le());
            }
        }
        self.reg[3] = 2;
        self.reg[15] = 0x400003;
        self.reg[8] = 2;
        self.reg[9] = 2;
        self.reg[12] = 1;
        self.reg[14] = 1;
        if let Some((i, v)) = self.fault {
            self.reg[i] = v;
        }
        Ok(WaitOutcome {
            status: u32::from(self.busy),
            flags: 0,
            timestamp_nsec: 0,
        })
    }
}

#[test]
fn counted_revision_and_stopped_controller_proof() {
    let mut bus = Mock::new();
    assert!(stopped(&bus));
    for version in [0, u32::MAX, COUNTED_VERSION ^ 1] {
        bus.reg[0] = version;
        let before = bus.reg;
        assert!(!stopped(&bus));
        assert!(bus.run(true).is_err());
        assert_eq!(bus.reg, before);
    }
    bus = Mock::new();
    for (i, v) in [(8, 2), (9, 3), (12, 1), (14, 1), (15, 1), (16, 1)] {
        bus.reg[i] = v;
        assert!(!stopped(&bus), "accepted SWREG{i}={v}");
        bus.reg[i] = 0;
    }
    bus.change = true;
    assert!(!stopped(&bus));
}

#[test]
fn synthesis_uses_the_product_specific_feature_bits() {
    let mut synth = Synthesis {
        raw: [
            0x8001_8000,
            0x454,
            0x0052_1e00,
            0x000a_0400,
            0x4890_10e0,
            u32::MAX,
            u32::MAX,
            0xc800_0000,
            0x1f84,
            0,
        ],
    };
    let caps = synth.caps().unwrap();
    assert!(caps.jpeg_supported && caps.addr64_supported);
    synth.raw[2] &= !(1 << 17);
    synth.raw[4] &= !(1 << 20);
    let caps = synth.caps().unwrap();
    assert!(!caps.jpeg_supported && !caps.addr64_supported);
    synth.raw[0] ^= 1 << 16;
    assert!(synth.caps().is_none());
}

#[test]
fn counted_probe_preserves_raw_irq_and_requires_the_whole_retirement() {
    assert!(Mock::new().run(false).is_err());
    for irq in [0, vcmd::IRQ_JMP] {
        let mut ok = Mock::new();
        ok.fault = Some((17, irq));
        let r = ok.run(true).unwrap();
        assert_eq!(
            (
                r.vcmd_irq_status,
                r.exe_cmdbuf_count,
                r.rdy_cmdbuf_count,
                r.observed_cb_id
            ),
            (irq, 1, 2, 1)
        );
    }
    for (i, v) in [
        (15, 0),
        (15, 1),
        (15, 2),
        (15, 4),
        (3, 0),
        (3, 1),
        (3, 3),
        (8, 1),
        (9, 1),
        (12, 0),
        (14, 0),
        (24, 1),
        (26, 0),
        (26, 2),
    ] {
        let mut bad = Mock::new();
        bad.fault = Some((i, v));
        assert!(bad.run(true).is_err(), "accepted SWREG{i}={v}");
    }
    for bit in 0..32 {
        if 1 << bit == vcmd::IRQ_JMP {
            continue;
        }
        for irq in [0, vcmd::IRQ_JMP] {
            let mut bad = Mock::new();
            bad.fault = Some((17, irq | (1 << bit)));
            assert!(bad.run(true).is_err(), "accepted extra IRQ bit {bit}");
        }
    }
    for (i, v) in [(0, 0), (3, 0), (3, 2), (24, 0), (26, 0), (26, 2), (27, 1)] {
        let mut bad = Mock::new();
        bad.dump = Some((i, v));
        assert!(bad.run(true).is_err(), "accepted dump[{i}]={v}");
    }
    let mut bad = Mock::new();
    bad.change = true;
    assert!(bad.run(true).is_err());
    let mut bad = Mock::new();
    bad.busy = true;
    assert!(bad.run(true).is_err());
}

#[test]
fn census_has_exact_read_packets_and_no_open_programming_path() {
    let core = DecCore::new(0).unwrap();
    let cb = 0xfff0_0000_0050_0000;
    let dst = cb + 8192;
    let plan = Probe::Synthesis.plan(core, DEC_FULL_MASK, cb, dst).unwrap();
    assert!(Probe::Synthesis.plan(core, 0, cb, dst).is_err());
    assert!(Probe::Synthesis.plan(core, DEC_FULL_MASK, cb, cb).is_err());
    assert!(
        Probe::Synthesis
            .plan(core, DEC_FULL_MASK, cb, dst + 128)
            .is_err()
    );
    assert_eq!(plan.cb_bytes.len(), 256);
    let word = |off| g2cf_proto::read_u32_le(&plan.cb_bytes, off);
    assert_eq!(word(32), (0x19 << 27) | (1 << 26) | 24);
    assert_eq!(word(36), (cb + 64) as u32);
    assert_eq!(word(40), (cb >> 32) as u32);
    assert_eq!(word(44), 1);
    let mut page = [crate::dec::GUARD_BYTE; 4096];
    let mut mock = Mock::new();
    assert!(run_verified_plan(&mut mock, &plan, &mut page, 10, 3).is_err());
    assert_eq!(mock.reg[18], 0);
    assert_eq!(mock.reg[16], 0);
    let mut corrupt = plan.clone();
    corrupt.cb_bytes[64] ^= 4;
    assert!(run_probe(&mut mock, &corrupt, &mut page, 10, 3, Probe::Synthesis).is_err());
    assert_eq!(mock.reg[18], 0);
    Probe::Synthesis.prepare(&mut page).unwrap();
    for (i, idx) in [0, 2, 50, 54, 56, 57, 61, 260, 309, 313]
        .into_iter()
        .enumerate()
    {
        let off = 64 + 16 * i;
        let start = 128 * (i + 1);
        assert_eq!(word(off), (0x16 << 27) | (1 << 16) | (0x1000 + 4 * idx));
        assert_eq!(word(off + 4), (dst + start as u64) as u32);
        assert_eq!(word(off + 8), (dst >> 32) as u32);
        assert_eq!(word(off + 12), 0);
        assert!(Probe::Synthesis.check(&page).is_err());
        let value = if i == 0 { 0x8001_1234 } else { idx };
        page[start..start + 4].copy_from_slice(&value.to_le_bytes());
    }
    assert_eq!(word(224), (0x16 << 27) | (27 << 16));
    assert_eq!(word(228), dst as u32);
    assert_eq!(word(232), (dst >> 32) as u32);
    assert_eq!(word(240), (0x19 << 27) | (1 << 25));
    let synth = Probe::Synthesis.check(&page).unwrap().unwrap();
    assert!(synth.caps().is_some());
    assert_eq!(synth.raw[8], 309);
    assert!(Probe::Counts.check(&page).is_err());
    for off in VcmdPlan::TARGET_ID_OFFSET + 8..4096 {
        if off >= 128 && off / 128 <= 10 && off % 128 < 4 {
            continue;
        }
        page[off] ^= 1;
        assert_eq!(Probe::Synthesis.check(&page), Err(Error::GuardCorrupted));
        page[off] ^= 1;
    }
}
