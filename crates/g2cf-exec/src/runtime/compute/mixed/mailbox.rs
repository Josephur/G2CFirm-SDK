// SPDX-License-Identifier: MIT OR Apache-2.0
//! Single producer on the scheduler's dedicated 64 KiB host CCB.
//! Requires the coherent, pinned WB host allocation and noncached DCCM
//! mapping of the Linux x86-64 SCAL owner. The CCB is normal memory.
//! Device stores retire before ACK. No host read races a device write.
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
    pub(super) session: &'a Session,
    map: Mapping,
    seq: u32,
    late: bool,
    caps: u32,
    pub(super) mhz: f64,
}

// A partial READ/STAGE or H6 readback can fail before its same-region
// posted-write drain. These pins don't distinguish that case from a final
// comparison failure. COMPARE itself never writes. The common ARC trap
// publishes 0xff after recording the exception (crt0.S).
fn unproven_transfer(op: u32, c: &abi::Ctrl) -> bool {
    c.ecr | c.eret | c.efa | c.erstatus != 0
        || matches!(c.fault, 0xff | wire::V5_H6_FAULT)
        || (c.fault == 14 && op != wire::COMPARE)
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
        let caps = match (caps, c.caps) {
            (wire::PROGRAM_CAPS, wire::PREFIX_CAPS) => wire::PREFIX_CAPS,
            _ => caps,
        };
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

    pub(super) fn buf_ptr(&self) -> *mut u32 {
        self.buf()
    }

    pub(super) fn set_flag_page(&mut self, page: Span) -> Result<()> {
        let addr = page.address() as u32;
        self.map.write(off!(flag_page), addr);
        if self.map.read(off!(flag_page)) != addr {
            return Err("scheduler flag_page readback".into());
        }
        Ok(())
    }

    pub(super) fn publish_async(&mut self, cmd: [u32; 64]) -> Result<u32> {
        if cmd[1] != self.next()? || cmd[63] != cmd[1] {
            return Err("invalid CCB generation".into());
        }
        // SAFETY: The binding is exclusive, aligned and idle. Mapping::write
        // fences CCB stores before publishing the sequence to the device.
        unsafe { ptr::copy_nonoverlapping(cmd.as_ptr(), self.buf(), 64) };
        self.seq = cmd[1];
        self.map.write(off!(seq), self.seq);
        Ok(self.seq)
    }

    pub(super) fn poll_ack(&self) -> (u32, u32) {
        (self.map.read(off!(ack)), self.map.read(off!(fault)))
    }

    pub(super) fn mark_late(&mut self) {
        self.late = true;
    }

    pub(super) fn v5_trace(&self) -> wire::V5Trace {
        // SAFETY: ACK (or fault publish) follows the last posted-store readback.
        // All fields are aligned u32 inside the checked 64 KiB CCB.
        let mut words = [0u32; wire::V5_TRACE_WORDS];
        for (i, slot) in words.iter_mut().enumerate() {
            *slot = unsafe {
                self.buf()
                    .add(wire::V5_TRACE_OFFSET / 4 + i)
                    .read_volatile()
            };
        }
        wire::V5Trace::from_words(&words)
    }

    pub(super) fn caps(&self) -> u32 {
        self.caps
    }

    /// Once all queues have retired, the scheduler only reads TPC control
    /// words and writes its dedicated CCB staging region. The owner can
    /// check the independent MME pair during that transfer on this thread.
    pub(super) fn tpc_report<T>(
        &mut self,
        flag: Span,
        count: usize,
        check: impl FnOnce() -> Result<T>,
    ) -> Result<(wire::TpcReport, T)> {
        let seq = self.next()?;
        let len = wire::tpc_report_bytes(count).map_err(|e| e.to_string())?;
        let cmd = if count == wire::TPC_REPORT_COUNT {
            wire::tpc_report(seq)
        } else if self.caps == wire::PREFIX_CAPS {
            wire::tpc_prefix(seq, count)
        } else {
            return Err("scheduler has no TPC prefix support".into());
        }
        .map_err(|e| e.to_string())?;
        self.set_flag_page(flag)?;
        // SAFETY: the terminal program drained, and the entire region is
        // inside the aligned staging page of this owner's exclusive CCB.
        unsafe {
            ptr::write_bytes(
                self.buf().cast::<u8>().add(wire::STAGE_OFFSET),
                POISON,
                wire::TPC_REPORT_BYTES,
            );
        }
        let checked = self.send_during(cmd, check)?;
        self.check_receipt(flag)?;
        let data = self.stage_readback(wire::TPC_REPORT_BYTES)?;
        if data[len..].iter().any(|v| *v != POISON) {
            return Err("scheduler changed the TPC report tail".into());
        }
        let report = if count == wire::TPC_REPORT_COUNT {
            wire::TpcReport::decode(&data, seq)
        } else {
            wire::TpcReport::decode_prefix(&data[..len], seq, count)
        }
        .map_err(|e| e.to_string())?;
        Ok((report, checked))
    }

    /// Last staging write before a program. The distinct MME tables are
    /// already installed and verified. No engine receives work until the
    /// zero page and the complete MME handshake have both been checked.
    pub(super) fn zero_flag<T>(
        &mut self,
        span: Span,
        configure: impl FnOnce() -> Result<T>,
    ) -> Result<T> {
        if span.bytes() != PAGE
            || !span.address().is_multiple_of(PAGE)
            || !self.session.shared_span()?.contains(span)
        {
            return Err("invalid V5 flag page".into());
        }
        let cmd = wire::stage(self.next()?).map_err(|e| e.to_string())?;
        self.set_flag_page(span)?;
        // SAFETY: exclusive, idle, fixed staging slot of the pinned CCB.
        unsafe {
            ptr::write_bytes(
                self.buf().cast::<u8>().add(wire::STAGE_OFFSET),
                0,
                PAGE as usize,
            );
        }
        let value = self.send_during(cmd, configure)?;
        self.check_receipt(span)?;
        Ok(value)
    }

    // Always observe retirement, including a refused MME check or unwind.
    // Callers cannot access this mailbox until the ACK or a terminal fault.
    fn send_during<T>(&mut self, cmd: [u32; 64], work: impl FnOnce() -> Result<T>) -> Result<T> {
        self.publish_async(cmd)?;
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(work));
        self.wait_ack(cmd[0])?;
        result.unwrap_or_else(|payload| std::panic::resume_unwind(payload))
    }

    /// Read the eDMA payload and verify that every remaining byte is zero.
    /// RPX5 copies whole bursts up to the payload end and compares both
    /// fresh 4 KiB pages. The caller checks even the in-burst padding.
    pub(super) fn feedback_page(&mut self, span: Span, bytes: usize) -> Result<Vec<u8>> {
        if self.caps != wire::PREFIX_CAPS
            || span.bytes() != PAGE
            || !span.address().is_multiple_of(PAGE)
            || !self.session.shared_span()?.contains(span)
        {
            return Err("invalid V5 prefix readback".into());
        }
        let cmd = wire::read_prefix(self.next()?, bytes).map_err(|e| e.to_string())?;
        self.set_flag_page(span)?;
        // SAFETY: the exclusive CCB staging slot has no outstanding command.
        // read_prefix validated the split before either length is used.
        unsafe {
            let buf = self.buf().cast::<u8>().add(wire::STAGE_OFFSET);
            ptr::write_bytes(buf, POISON, bytes);
            ptr::write_bytes(buf.add(bytes), 0, PAGE as usize - bytes);
        }
        self.send(cmd)?;
        self.check_receipt(span)?;
        self.stage_readback(PAGE as usize)
    }

    pub(super) fn compare_page(&mut self, span: Span, expected: &[u8]) -> Result<()> {
        if expected.len() != PAGE as usize
            || span.bytes() != PAGE
            || !span.address().is_multiple_of(PAGE)
            || !self.session.shared_span()?.contains(span)
        {
            return Err("invalid V5 page comparison".into());
        }
        let cmd = wire::compare_page(self.next()?).map_err(|e| e.to_string())?;
        self.set_flag_page(span)?;
        // SAFETY: the acknowledged previous generation no longer accesses
        // staging. The immutable expected image is in a separate allocation.
        unsafe {
            ptr::copy_nonoverlapping(
                expected.as_ptr(),
                self.buf().cast::<u8>().add(wire::STAGE_OFFSET),
                expected.len(),
            );
        }
        self.send(cmd)?;
        self.check_receipt(span)?;
        if self.stage_readback(expected.len())? != expected {
            return Err("V5 comparison source changed".into());
        }
        Ok(())
    }

    pub(super) fn stage_readback(&self, len: usize) -> Result<Vec<u8>> {
        if len > PAGE as usize {
            return Err("stage readback exceeds 4 KiB".into());
        }
        let mut out = vec![0u8; len];
        // SAFETY: fixed 4 KiB staging slot inside the exclusive checked CCB.
        unsafe {
            let src = self.buf().cast::<u8>().add(wire::STAGE_OFFSET);
            ptr::copy_nonoverlapping(src, out.as_mut_ptr(), len);
        }
        Ok(out)
    }

    pub(super) fn next(&self) -> Result<u32> {
        self.seq
            .checked_add(1)
            .ok_or("scheduler generation exhausted".into())
    }

    pub(super) fn send(&mut self, cmd: [u32; 64]) -> Result<()> {
        self.publish_async(cmd)?;
        self.wait_ack(cmd[0])
    }

    fn wait_ack(&mut self, op: u32) -> Result<()> {
        let start = Instant::now();
        let mut late = false;
        while self.map.read(off!(ack)) != self.seq {
            if self.map.read(off!(fault)) != 0 {
                let c = self.snapshot();
                if !unproven_transfer(op, &c) {
                    return Err(format!("scheduler rejected command {c:#x?}").into());
                }
                use std::io::Write;
                let _ = writeln!(
                    std::io::stderr().lock(),
                    "unconfirmed scheduler transfer {op:#x}, retaining lease and mappings {c:#x?}"
                );
                // No later read of DCCM can prove retirement in the
                // upstream PCIe aperture. Keep both mappings pinned.
                loop {
                    std::thread::park();
                }
            }
            if !late && start.elapsed() > Duration::from_secs(3) {
                late = true;
                use std::io::Write;
                let _ = writeln!(
                    std::io::stderr().lock(),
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
        self.validate_receipt(&c, page)?;
        Ok(c)
    }

    fn check_receipt(&self, page: Span) -> Result<()> {
        self.validate_receipt(&sched::receipt(&self.map), page)
    }

    fn validate_receipt(&self, c: &abi::Ctrl, page: Span) -> Result<()> {
        let base = self.session.compute.ring.info.core_address;
        if self.late
            || !sched::ready_with_caps(c, base, self.caps)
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
        Ok(())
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
            let page = span.subspan(i as u64 * PAGE, PAGE)?;
            self.map.write(off!(flag_page), page.address() as u32);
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
            self.check_receipt(page)?;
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
            if trace_steps.is_some_and(|n| {
                (stamps..end).contains(&i) && (i >= ci || (i - stamps) % (abi::SLOTS as usize) < n)
            }) {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn faults_before_the_write_drain_require_retention() {
        let mut c = abi::Ctrl {
            fault: 14,
            ..Default::default()
        };
        for op in [wire::READ, wire::READ_PREFIX, wire::STAGE] {
            assert!(unproven_transfer(op, &c));
        }
        assert!(!unproven_transfer(wire::COMPARE, &c));
        c.fault = wire::V5_H6_FAULT;
        assert!(unproven_transfer(wire::H6_INSTALL, &c));
        c.fault = 13;
        assert!(!unproven_transfer(wire::READ_PREFIX, &c));
        c.ecr = 1;
        assert!(unproven_transfer(wire::READ_PREFIX, &c));
        c.ecr = 0;
        c.fault = 0xff;
        assert!(unproven_transfer(wire::COMPARE, &c));
    }
}
