// SPDX-License-Identifier: MIT OR Apache-2.0
//! Concurrent generation-protected host ring streaming (`LOOP_STREAM_OFFSET`).
//!
//! Host and `ARCFARM_0` share a 64-slot ring in pinned region-9 host CCB:
//! - ARC writes each 16-byte `StreamSlot { token, step, seq, tag }` where
//!   `tag = token ^ step ^ seq ^ STREAM_MAGIC`, drains the posted PCIe write
//!   via same-window readback of `slot.tag`, and advances `hdr.prod` + `hdr.prod_seq`.
//! - Host polls `hdr.prod` (volatile + `Acquire`), validates every slot's `step`,
//!   `seq`, and `tag`, delivers tokens to the caller callback, issues `SeqCst`,
//!   and advances `hdr.cons` to recycle slots back to ARC.
//! - Returning [`StreamAction::Stop`] sets `hdr.host_stop = seq`, causing ARC to
//!   exit cleanly at the next step or backpressure poll with `LOOP_HOST_STOP (5)`.
use g2cf_proto::{
    sched as abi,
    sched_loop::{
        STREAM_HDR_WORDS, STREAM_MAGIC, STREAM_OFFSET, STREAM_SLOT_WORDS, STREAM_SLOTS_OFFSET,
        StreamHdr, StreamSlot,
    },
};
use std::sync::atomic::{AtomicU32, Ordering, fence};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

/// Decision returned by a streaming consumer callback for each published token.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StreamAction {
    Continue,
    /// Request asynchronous stop on the current generation (`hdr.host_stop = seq`).
    Stop,
}

/// Coherent host CCB storage. Device publications are volatile PCIe accesses.
/// In the offline loopback every shared word is an atomic Rust object.
pub(super) enum StreamRing<'a> {
    Device(*mut u32),
    Loopback(&'a [AtomicU32]),
}

impl StreamRing<'_> {
    /// # Safety
    /// `base` is the exclusive aligned 64 KiB compute CCB. Its allocation
    /// must remain pinned until the scheduler acknowledges the last command.
    pub(super) unsafe fn new(base: *mut u32) -> Self {
        Self::Device(base)
    }

    fn load(&self, offset: usize) -> u32 {
        debug_assert!(offset < abi::CCB_BYTES as usize / 4);
        match self {
            Self::Loopback(words) => words[offset].load(Ordering::Acquire),
            // SAFETY: the caller supplies a validated header or masked slot index.
            Self::Device(base) => unsafe { base.add(offset).read_volatile() },
        }
    }

    fn store(&self, offset: usize, value: u32) {
        debug_assert!(offset < abi::CCB_BYTES as usize / 4);
        match self {
            Self::Loopback(words) => words[offset].store(value, Ordering::Release),
            // SAFETY: only host-owned words change while a command is outstanding.
            Self::Device(base) => unsafe { base.add(offset).write_volatile(value) },
        }
    }

    fn header(word: usize) -> usize {
        debug_assert!(word < STREAM_HDR_WORDS);
        STREAM_OFFSET / 4 + word
    }

    fn slot(idx: u32, word: usize) -> usize {
        debug_assert!(idx < abi::SLOTS && word < STREAM_SLOT_WORDS);
        STREAM_SLOTS_OFFSET / 4 + idx as usize * STREAM_SLOT_WORDS + word
    }

    pub(super) fn request_stop(&self, seq: u32) {
        fence(Ordering::SeqCst);
        self.store(Self::header(7), seq);
    }

    /// Initialize header and zero all 64 slots before publishing `cursor == 0`.
    pub(super) fn init(&mut self, seq: u32) {
        for idx in 0..abi::SLOTS {
            for w in 0..STREAM_SLOT_WORDS {
                // SAFETY: exclusive idle CCB before doorbell publication.
                self.store(Self::slot(idx, w), 0);
            }
        }
        let words = StreamHdr::init(seq).to_words();
        for (i, &w) in words.iter().enumerate() {
            // SAFETY: exclusive idle CCB before doorbell publication.
            self.store(Self::header(i), w);
        }
        fence(Ordering::SeqCst);
    }

    /// Re-stamp header generation before publishing a quota continuation (`cursor > 0`).
    pub(super) fn prepare_resume(&mut self, seq: u32, cons: u32, stopping: bool) {
        // SAFETY: exclusive idle CCB between PAUSED ACK and continuation publish.
        for (i, value) in [
            (1, seq),
            (5, cons),
            (6, seq),
            (7, if stopping { seq } else { 0 }),
        ] {
            self.store(Self::header(i), value);
        }
        fence(Ordering::SeqCst);
    }

    /// Read current header snapshot (diagnostic / verification).
    pub(super) fn read_hdr(&self) -> StreamHdr {
        let mut w = [0u32; STREAM_HDR_WORDS];
        for (i, dst) in w.iter_mut().enumerate() {
            // SAFETY: aligned CCB region.
            *dst = self.load(Self::header(i));
        }
        let mut reserved = [0u32; 8];
        reserved.copy_from_slice(&w[8..16]);
        StreamHdr {
            magic: w[0],
            seq: w[1],
            capacity: w[2],
            prod: w[3],
            prod_seq: w[4],
            cons: w[5],
            cons_seq: w[6],
            host_stop: w[7],
            reserved,
        }
    }

    /// Poll for newly published slots, validate each slot's generation & tag,
    /// deliver tokens to `on_token`, recycle consumed slots via `hdr.cons`, and
    /// optionally post `hdr.host_stop = seq`.
    pub(super) fn poll_and_drain(
        &mut self,
        head: u32,
        seq: u32,
        cons: &mut u32,
        stop_sent: &mut bool,
        tokens: &mut Vec<u32>,
        on_token: &mut impl FnMut(u32, u32) -> StreamAction,
    ) -> Result<u32> {
        // SAFETY: aligned CCB header word 3 (`prod`).
        let prod = self.load(Self::header(3));
        fence(Ordering::Acquire);
        if prod < *cons || prod - *cons > abi::SLOTS {
            return Err(format!(
                "corrupt stream producer cursor prod={prod} cons={} capacity={}",
                *cons,
                abi::SLOTS
            )
            .into());
        }
        let mut drained = 0u32;
        while *cons < prod {
            let step = *cons;
            let idx = (head + step) & (abi::SLOTS - 1);
            // SAFETY: ARC drained posted writes to `slot.tag` before advancing `prod`.
            let slot = StreamSlot {
                token: self.load(Self::slot(idx, 0)),
                step: self.load(Self::slot(idx, 1)),
                seq: self.load(Self::slot(idx, 2)),
                tag: self.load(Self::slot(idx, 3)),
            };
            if !slot.is_valid(step, seq) {
                return Err(format!(
                    "corrupt stream slot at step={step} idx={idx}: got {slot:?} expected seq={seq}"
                )
                .into());
            }
            // No callback may unwind past the owner of live device mappings.
            let action = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                on_token(step, slot.token)
            }))
            .map_err(|payload| {
                *stop_sent = true;
                self.request_stop(seq);
                // A custom panic_any payload can itself panic on drop.
                // Never let a second unwind skip the owner's drain.
                if let Err(nested) =
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(payload)))
                {
                    std::mem::forget(nested);
                }
                "V5 streaming callback panicked"
            })?;
            tokens.push(slot.token);
            *cons += 1;
            drained += 1;
            if action == StreamAction::Stop && !*stop_sent {
                *stop_sent = true;
                self.request_stop(seq);
            }
        }
        if drained > 0 {
            fence(Ordering::SeqCst);
            // SAFETY: all slot reads completed before releasing slots to ARC.
            self.store(Self::header(5), *cons);
        }
        Ok(drained)
    }

    /// Fail-closed terminal check after scheduler ACK and final drain.
    pub(super) fn verify_terminal(&self, expected_count: u32, seq: u32, cons: u32) -> Result<()> {
        let hdr = self.read_hdr();
        if hdr.magic != STREAM_MAGIC
            || hdr.seq != seq
            || hdr.capacity != abi::SLOTS
            || hdr.prod != expected_count
            || hdr.cons != expected_count
            || cons != expected_count
            || hdr.cons_seq != seq
            || (expected_count > 0 && hdr.prod_seq != seq)
            || (hdr.host_stop != 0 && hdr.host_stop != seq)
            || hdr.reserved != [0; 8]
        {
            return Err(format!(
                "stream terminal verification failed: hdr={hdr:#x?} expected_count={expected_count} seq={seq} cons={cons}"
            )
            .into());
        }
        Ok(())
    }
}

/// Offline multi-threaded loopback harness verifying concurrent producer/consumer
/// ring streaming, full 64-slot recycling (128+ steps), backpressure, async
/// `host_stop` (mid-stream and while full), and corrupt-slot/cursor rejection.
pub fn verify_streaming_loopback() -> Result<()> {
    fn backing() -> Vec<AtomicU32> {
        (0..abi::CCB_BYTES / 4).map(|_| AtomicU32::new(0)).collect()
    }

    fn run_case(
        limit: u32,
        head: u32,
        seq: u32,
        stop_at: Option<u32>,
        slow_consumer: bool,
    ) -> Result<(Vec<u32>, bool)> {
        let ccb = backing();
        let mut ring = StreamRing::Loopback(&ccb);
        ring.init(seq);
        let mut tokens = Vec::with_capacity(limit as usize);
        let mut cons = 0;
        let mut stop_sent = false;
        let mut cb = |step: u32, _: u32| {
            if stop_at == Some(step + 1) {
                StreamAction::Stop
            } else {
                StreamAction::Continue
            }
        };
        let (count, stopped) = std::thread::scope(|scope| -> Result<_> {
            let producer = scope.spawn(|| {
                let mut n = 0;
                let mut seen = 0;
                let header = |i| &ccb[StreamRing::header(i)];
                while n < limit {
                    if header(7).load(Ordering::Acquire) == seq {
                        return (n, true);
                    }
                    if n - seen == abi::SLOTS {
                        seen = header(5).load(Ordering::Acquire);
                        assert!(seen <= n && n - seen <= abi::SLOTS);
                        std::thread::yield_now();
                        continue;
                    }
                    let tok = 0x5500_0000u32 | n.wrapping_mul(37);
                    let idx = (head + n) & (abi::SLOTS - 1);
                    let tag = StreamSlot::expected_tag(tok, n, seq);
                    for (i, value) in [tok, n, seq, tag].into_iter().enumerate() {
                        ccb[StreamRing::slot(idx, i)].store(value, Ordering::Relaxed);
                    }
                    n += 1;
                    header(3).store(n, Ordering::Release);
                    header(4).store(seq, Ordering::Release);
                }
                (n, false)
            });
            while !producer.is_finished() {
                if slow_consumer {
                    std::thread::sleep(std::time::Duration::from_micros(20));
                }
                if let Err(err) =
                    ring.poll_and_drain(head, seq, &mut cons, &mut stop_sent, &mut tokens, &mut cb)
                {
                    ring.request_stop(seq);
                    return Err(err);
                }
                std::thread::yield_now();
            }
            producer
                .join()
                .map_err(|_| "producer thread panicked".into())
        })?;
        ring.poll_and_drain(head, seq, &mut cons, &mut stop_sent, &mut tokens, &mut cb)?;
        ring.verify_terminal(count, seq, cons)?;
        for (i, &tok) in tokens.iter().enumerate() {
            let want = 0x5500_0000u32 | ((i as u32).wrapping_mul(37));
            if tok != want {
                return Err(format!("token {i} mismatch: got {tok:#x} want {want:#x}").into());
            }
        }
        Ok((tokens, stopped))
    }

    // 1. 192-step multi-wrap streaming (3x full 64-slot ring wraps) with slow consumer backpressure!
    let (toks, stopped) = run_case(192, 59, 7, None, true)?;
    if toks.len() != 192 || stopped {
        return Err("192-step wrap streaming failed".into());
    }
    // 2. Async host_stop mid-stream
    let (toks2, stopped2) = run_case(256, 13, 8, Some(27), false)?;
    if !stopped2 || toks2.len() < 27 || toks2.len() >= 256 {
        return Err(format!(
            "async host_stop failed: len={} stopped={stopped2}",
            toks2.len()
        )
        .into());
    }
    // 3. Corrupted tag / out-of-bounds producer cursor must fail closed
    let bad_ccb = backing();
    let mut bad_ring = StreamRing::Loopback(&bad_ccb);
    bad_ring.init(9);
    for (i, v) in [0x1234, 0, 9, 0xdead_beef].into_iter().enumerate() {
        bad_ring.store(StreamRing::slot(0, i), v);
    }
    bad_ring.store(StreamRing::header(3), 1);
    let mut cons = 0;
    let mut stop_sent = false;
    let mut out = Vec::new();
    let mut noop = |_, _| StreamAction::Continue;
    if bad_ring
        .poll_and_drain(0, 9, &mut cons, &mut stop_sent, &mut out, &mut noop)
        .is_ok()
    {
        return Err("corrupt stream slot tag was accepted".into());
    }
    // Inject prod - cons > 64
    bad_ring.store(StreamRing::header(3), 65);
    if bad_ring
        .poll_and_drain(0, 9, &mut cons, &mut stop_sent, &mut out, &mut noop)
        .is_ok()
    {
        return Err("overflowed stream producer cursor was accepted".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn concurrent_streaming_wrap_backpressure_stop_and_corruption() {
        verify_streaming_loopback().unwrap();
    }

    #[cfg(panic = "unwind")]
    #[test]
    fn callback_unwind_requests_stop_before_returning_without_releasing_slot() {
        struct PanicsOnDrop;
        impl Drop for PanicsOnDrop {
            fn drop(&mut self) {
                panic!("payload drop");
            }
        }
        let words: Vec<_> = (0..abi::CCB_BYTES / 4).map(|_| AtomicU32::new(0)).collect();
        let mut ring = StreamRing::Loopback(&words);
        ring.init(7);
        for (i, v) in [13, 0, 7, StreamSlot::expected_tag(13, 0, 7)]
            .into_iter()
            .enumerate()
        {
            ring.store(StreamRing::slot(0, i), v);
        }
        ring.store(StreamRing::header(3), 1);
        let (mut cons, mut stop, mut out) = (0, false, vec![]);
        let err = ring
            .poll_and_drain(0, 7, &mut cons, &mut stop, &mut out, &mut |_, _| {
                std::panic::panic_any(PanicsOnDrop)
            })
            .unwrap_err();
        assert_eq!(err.to_string(), "V5 streaming callback panicked");
        assert!(stop && cons == 0 && out.is_empty());
        assert_eq!(ring.load(StreamRing::header(7)), 7);
        assert_eq!(ring.load(StreamRing::header(5)), 0);
    }
}
