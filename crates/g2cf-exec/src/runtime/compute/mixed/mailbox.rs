// SPDX-License-Identifier: MIT OR Apache-2.0
//! Single producer on the scheduler's dedicated 64 KiB host CCB.
use super::*;
use crate::runtime::control::Mapping;
use std::sync::atomic::{Ordering, fence};
use std::time::Instant;

macro_rules! off {
    ($field:ident) => {
        abi::CTRL_OFFSET + std::mem::offset_of!(abi::Ctrl, $field) as u32
    };
}

pub(super) struct Mailbox<'a> {
    session: &'a Session,
    map: Mapping,
    seq: u32,
    late: bool,
    caps: u32,
    pub(super) mhz: f64,
}

impl<'a> Mailbox<'a> {
    pub(super) fn open(session: &'a Session) -> Result<Self> {
        Self::with_caps(session, abi::MIXED_CAPS)
    }

    pub(super) fn with_caps(session: &'a Session, caps: u32) -> Result<Self> {
        let map = Mapping::scheduler(&session.dev)?;
        let ring = &session.compute.ring;
        let host = ring.info.core_address;
        let page = session.shared.info.core_address;
        let c = sched::snapshot(&map);
        if !sched::ready_with_caps(&c, host, caps)
            || !abi::valid_buffers(host, ring.bytes.try_into()?, page)
            || c.seq | c.ack | c.count | c.ecr | c.eret | c.efa | c.erstatus != 0
            || !ring.info.host_address.cast::<u32>().is_aligned()
            || c.heartbeat == map.read(off!(heartbeat))
        {
            return Err(format!("invalid scheduler boot or owner {c:#x?}").into());
        }
        let mhz = sched::calibrate(&map)?;
        for (offset, value) in [
            (off!(flag_page), page),
            (off!(host_base), host),
            (off!(size), abi::CCB_BYTES),
        ] {
            map.write(offset, value);
            if map.read(offset) != value {
                return Err("scheduler binding readback".into());
            }
        }
        Ok(Self {
            session,
            map,
            seq: 0,
            caps,
            late: false,
            mhz,
        })
    }

    fn buf(&self) -> *mut u32 {
        self.session.compute.ring.info.host_address.cast()
    }

    pub(super) fn next(&self) -> Result<u32> {
        self.seq
            .checked_add(1)
            .ok_or("scheduler generation exhausted".into())
    }

    pub(super) fn send(&mut self, cmd: [u32; 64]) -> Result<()> {
        if cmd[1] != self.next()? || cmd[63] != cmd[1] {
            return Err("invalid CCB generation".into());
        }
        // SAFETY: The binding is exclusive, aligned and idle. Mapping::write
        // fences CCB stores before publishing the sequence to the device.
        unsafe { ptr::copy_nonoverlapping(cmd.as_ptr(), self.buf(), 64) };
        self.seq = cmd[1];
        self.map.write(off!(seq), self.seq);
        let start = Instant::now();
        let mut late = false;
        while self.map.read(off!(ack)) != self.seq {
            if self.map.read(off!(fault)) != 0 {
                return Err(format!("scheduler rejected command {:#x?}", self.snapshot()).into());
            }
            if !late && start.elapsed() > Duration::from_secs(3) {
                late = true;
                eprintln!(
                    "pending scheduler, retaining lease and mappings {:#x?}",
                    self.snapshot()
                );
            }
            if late {
                std::thread::sleep(Duration::from_millis(100));
            }
        }
        fence(Ordering::SeqCst);
        // A PAUSED generation still has a live ticket consumer. Report
        // late acknowledgements only after its terminal drain.
        self.late |= late;
        Ok(())
    }

    pub(super) fn reason(&self) -> u32 {
        self.map.read(off!(reason))
    }

    /// After terminal ACK, read the child's target without taking a second
    /// complete control snapshot. The owner still verifies all fields.
    pub(super) fn count(&self) -> u32 {
        self.map.read(off!(count))
    }

    pub(super) fn snapshot(&self) -> abi::Ctrl {
        sched::snapshot(&self.map)
    }

    pub(super) fn check(&self, page: Span) -> Result<abi::Ctrl> {
        let c = self.snapshot();
        let base = self.session.compute.ring.info.core_address;
        if self.late
            || !sched::ready_with_caps(&c, base, self.caps)
            || (c.seq, c.ack, c.flag_page, c.host_base, c.size)
                != (
                    self.seq,
                    self.seq,
                    page.address() as u32,
                    base,
                    abi::CCB_BYTES,
                )
            || c.ecr | c.eret | c.efa | c.erstatus != 0
        {
            return Err(format!("scheduler state {c:#x?}").into());
        }
        Ok(c)
    }

    pub(super) fn trace(&self) -> wire::Trace {
        // SAFETY: ACK follows the last posted-store readback. All fields are
        // aligned u32, all bit patterns valid, entirely inside the checked CCB.
        unsafe {
            self.buf()
                .byte_add(wire::TRACE_OFFSET)
                .cast::<wire::Trace>()
                .read_volatile()
        }
    }

    pub(super) fn token(&self, slot: u32) -> Result<u32> {
        if slot >= abi::SLOTS {
            return Err("invalid scheduler ring slot".into());
        }
        // SAFETY: called after terminal ACK. Every slot lies within the
        // retained, aligned region-9 CCB and has a valid u32 representation.
        Ok(unsafe {
            self.buf()
                .add((abi::RING_OFFSET / 4 + slot) as usize)
                .read_volatile()
        })
    }

    pub(super) fn audit(&mut self) -> Result<[u32; wire::WORKERS]> {
        let cmd = wire::audit(self.next()?).map_err(|e| e.to_string())?;
        self.send(cmd)?;
        self.check(self.session.shared_span()?)?;
        let trace = self.trace();
        trace
            .check(&trace.ci, 0, 0, self.seq)
            .map_err(|e| e.to_string())?;
        println!(
            "PASS scheduler audited 26 empty 2048-byte queues, CI {:?}",
            trace.ci
        );
        Ok(trace.ci)
    }
}

impl Mailbox<'_> {
    /// Transfer one page per acknowledged command. Only pinned region-5
    /// allocations are eligible. No PDMA or stock scheduler stream is used.
    fn transfer(&mut self, span: Span, data: &mut [u8], read: bool) -> Result<()> {
        if span.bytes() != data.len() as u64
            || !span.address().is_multiple_of(PAGE)
            || !span.bytes().is_multiple_of(PAGE)
            || !self.session.shared_span()?.contains(span)
        {
            return Err("invalid scheduler staging range".into());
        }
        // SAFETY: fixed 4 KiB slot inside the exclusive checked CCB.
        let buf = unsafe { self.buf().cast::<u8>().add(wire::STAGE_OFFSET) };
        for (i, bytes) in data.chunks_exact_mut(PAGE as usize).enumerate() {
            let mut cmd = wire::stage(self.next()?).map_err(|e| e.to_string())?;
            let addr = span.address() as u32 + i as u32 * PAGE as u32;
            self.map.write(off!(flag_page), addr);
            if read {
                cmd[0] = wire::READ;
            } else {
                // SAFETY: prior transfer has acknowledged, and the source
                // bytes are a separate allocation of this exact length.
                unsafe {
                    ptr::copy_nonoverlapping(bytes.as_ptr(), buf, bytes.len());
                }
            }
            self.send(cmd)?;
            if read {
                // SAFETY: ACK follows device-side readback of every word.
                unsafe {
                    ptr::copy_nonoverlapping(buf, bytes.as_mut_ptr(), bytes.len());
                }
            }
        }
        Ok(())
    }

    pub(super) fn put(&mut self, span: Span, data: &[u8]) -> Result<()> {
        if data.len() as u64 > span.bytes() {
            return Err("scheduler staging overflow".into());
        }
        let mut image = vec![0; span.bytes() as usize];
        image[..data.len()].copy_from_slice(data);
        self.transfer(span, &mut image, false)
    }

    pub(super) fn get(&mut self, span: Span) -> Result<Vec<u8>> {
        let mut image = vec![0; span.bytes() as usize];
        self.transfer(span, &mut image, true)?;
        Ok(image)
    }

    pub(super) fn poison(&mut self) {
        // SAFETY: prior generation has drained. The next command will
        // replace only its own first 256 bytes, token ring and trace.
        unsafe { ptr::write_bytes(self.buf(), POISON, CCB as usize / 4) };
    }

    pub(super) fn verify_recurrence(&mut self, page: Span) -> Result<()> {
        for case in sched::cases() {
            self.poison();
            let cmd = case.encode(self.next()?).map_err(|e| e.to_string())?;
            self.send(cmd)?;
            let mut ring = [u32::from_le_bytes([POISON; 4]); 64];
            let (count, reason, token) = case.expected(&mut ring).map_err(|e| e.to_string())?;
            let c = self.check(page)?;
            if (c.count, c.reason, c.last_token, c.polls, c.flag)
                != (
                    count,
                    reason,
                    token,
                    count + 1,
                    u32::from(reason == abi::STOP),
                )
                || !sched::timing_valid(&c)
            {
                return Err(format!("V1 recurrence mismatch {c:?}").into());
            }
            self.check_ccb(&cmd, &ring, None)?;
        }
        println!("PASS V1 recurrence with six exits and full CCB guards");
        Ok(())
    }

    pub(super) fn check_ccb(
        &self,
        last: &[u32; 64],
        tokens: &[u32; 64],
        trace_steps: Option<usize>,
    ) -> Result<()> {
        let first = abi::RING_OFFSET as usize / 4;
        let stamps = wire::TRACE_OFFSET / 4;
        let end = stamps + std::mem::size_of::<wire::Trace>() / 4;
        let ci = stamps + std::mem::offset_of!(wire::Trace, ci) / 4;
        for i in 0..CCB as usize / 4 {
            // Trace::check covers active stamps and the complete suffix.
            // Verify both unused stamp tails still contain the poison.
            if let Some(n) = trace_steps
                && (stamps..end).contains(&i)
                && (i >= ci || (i - stamps) % (abi::SLOTS as usize) < n)
            {
                continue;
            }
            let expected = if i < 64 {
                last[i]
            } else if (first..first + 64).contains(&i) {
                tokens[i - first]
            } else {
                u32::from_le_bytes([POISON; 4])
            };
            // SAFETY: aligned CCB is idle, acknowledged and retained.
            let got = unsafe { self.buf().add(i).read_volatile() };
            if got != expected {
                return Err(format!("CCB word {i} got {got:#x}, expected {expected:#x}").into());
            }
        }
        Ok(())
    }
}
