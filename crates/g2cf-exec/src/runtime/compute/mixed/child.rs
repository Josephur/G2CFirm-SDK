// SPDX-License-Identifier: MIT OR Apache-2.0
//! One gated HBM-to-HBM packet per iteration. Only the worker can publish
//! the stop word and the payload. Inactive words and pages remain poisoned.
use super::*;
use g2cf_proto::edma::{Descriptor, H2H, Ring};

const TRANSFER: u32 = 384;
const MARK: u32 = 0x4120_0000;

#[derive(Clone, Copy, Debug)]
pub(super) struct Case {
    pub limit: u32,
    pub quota: u32,
    pub policy: wire::CiPolicy,
    pub eos_at: u32,
    pub stop_at: u32,
}
impl Case {
    pub(super) fn bounded(limit: u32, quota: u32) -> Self {
        Self {
            limit,
            quota,
            policy: wire::CiPolicy::Drain,
            eos_at: 0,
            stop_at: 0,
        }
    }
    pub(super) fn step(self) -> wire::Step {
        wire::Step {
            limit: self.limit,
            head: 61,
            gate: ID + 2,
            completion: ID + 3,
            initial: 0,
            delta: 1,
            stop: 0,
            payload: 128,
            stride: 4,
            eos: if self.eos_at == 0 {
                u32::MAX
            } else {
                token(self.eos_at)
            },
        }
    }
    pub(super) fn expected(self) -> (u32, u32) {
        if self.stop_at != 0 && (self.eos_at == 0 || self.stop_at <= self.eos_at) {
            (self.stop_at, abi::STOP)
        } else if self.eos_at != 0 {
            (self.eos_at, abi::EOS)
        } else {
            (self.limit, abi::LIMIT)
        }
    }
    pub(super) fn counters(self, mixed: bool) -> [u32; 8] {
        let n = self.expected().0;
        let k = if mixed { n } else { 0 };
        [
            4 * k,
            24 * k,
            if n < self.limit { 32767 } else { n },
            n,
            k,
            0,
            0,
            0,
        ]
    }
}

fn token(n: u32) -> u32 {
    MARK + n * 37
}
pub(super) struct Child {
    pub flag: Span,
    ring: Span,
    source: Span,
    pub generation: u32,
}

impl Child {
    pub(super) fn allocate(arena: &mut Arena) -> Result<Self> {
        Ok(Self {
            flag: arena.persistent(PAGE, PAGE)?,
            ring: arena.persistent(PAGE, PAGE)?,
            source: arena.persistent(u64::from(TRANSFER * abi::SLOTS), PAGE)?,
            generation: 0,
        })
    }

    fn source_image(&self, case: Case, mixed: bool) -> Vec<u8> {
        let mut bytes = vec![POISON; self.source.bytes() as usize];
        for (index, chunk) in bytes.chunks_exact_mut(TRANSFER as usize).enumerate() {
            let n = index as u32 + 1;
            let stop = u32::from(n == case.stop_at);
            chunk[..4].copy_from_slice(&stop.to_le_bytes());
            for i in 0..abi::SLOTS {
                let offset = 128 + 4 * i as usize;
                // A stale DMA pass cannot satisfy the next iteration.
                let word = if !mixed || n == i + 1 {
                    token(i + 1)
                } else {
                    0xdead_beef
                };
                chunk[offset..offset + 4].copy_from_slice(&word.to_le_bytes());
            }
        }
        bytes
    }

    pub(super) fn stage(&mut self, io: &mut Mailbox<'_>, case: Case, mixed: bool) -> Result<()> {
        self.generation += 1;
        let source = self.source_image(case, mixed);
        let s = case.step();
        let ring = Ring {
            initial: s.initial,
            repeat: s.limit,
            gate: Some(s.gate),
            hbm: Window {
                base: self.flag.address(),
                bytes: (self.source.address() + self.source.bytes() - self.flag.address())
                    .try_into()?,
                alignment: 128,
            },
            sram: Window::default(),
            host: Window::default(),
            entries: &[Descriptor {
                src: self.source.address(),
                dst: self.flag.address(),
                bytes: TRANSFER,
                flags: H2H,
                sob: s.completion,
                delta: s.delta,
            }],
        };
        let image = if mixed {
            ring.encode_stream(self.generation, TRANSFER)
        } else {
            ring.encode(self.generation)
        }
        .map_err(|e| e.to_string())?;
        io.put(self.source, &source)?;
        io.put(self.ring, &bytes(&image))?;
        let mut flag = vec![POISON; PAGE as usize];
        flag[..4].fill(0);
        // Rebind the HBM flag page last. STAGE includes full ARC readback.
        io.put(self.flag, &flag)?;
        io.check(self.flag)?;
        io.poison();
        Ok(())
    }

    pub(super) fn run(
        &self,
        io: &mut Mailbox<'_>,
        worker: &edma::Worker,
        sync: &Resources,
        case: Case,
        commands: &[[u32; 64]],
    ) -> Result<(usize, Duration)> {
        Dispatch {
            ring: self.ring,
            generation: self.generation,
            bytes: TRANSFER,
            commands,
            expected: Some(case.expected().0),
        }
        .run(io, worker, sync)
    }

    pub(super) fn verify(
        &self,
        io: &mut Mailbox<'_>,
        case: Case,
        mixed: bool,
        last: &[u32; 64],
    ) -> Result<abi::Ctrl> {
        let c = io.check(self.flag)?;
        let (count, reason) = case.expected();
        if (c.count, c.reason, c.last_token, c.flag, c.gaps, c.polls)
            != (
                count,
                reason,
                token(count),
                u32::from(reason == abi::STOP),
                count - 1,
                count + if mixed { count.div_ceil(case.quota) } else { 1 },
            )
        {
            return Err(format!("unexpected step exit {c:?} for {case:?}").into());
        }
        let mut ring = [u32::from_le_bytes([POISON; 4]); 64];
        for i in 0..count {
            ring[((case.step().head + i) % abi::SLOTS) as usize] = token(i + 1);
        }
        io.check_ccb(last, &ring, mixed.then_some(count as usize))?;
        let source = self.source_image(case, mixed);
        let i = if mixed { count as usize - 1 } else { 0 };
        let mut flag = vec![POISON; PAGE as usize];
        let len = TRANSFER as usize;
        flag[..len].copy_from_slice(&source[i * len..(i + 1) * len]);
        if io.get(self.flag)? != flag || io.get(self.source)? != source {
            return Err("eDMA source, stop, payload or guard mismatch".into());
        }
        Ok(c)
    }
}

/// Common lifetime boundary for V2, V3 and V4. A data-dependent graph
/// learns its terminal count only after the final scheduler reply.
pub(super) struct Dispatch<'a> {
    pub ring: Span,
    pub generation: u32,
    pub bytes: u32,
    pub commands: &'a [[u32; 64]],
    pub expected: Option<u32>,
}

impl Dispatch<'_> {
    pub(super) fn run(
        &self,
        io: &mut Mailbox<'_>,
        worker: &edma::Worker,
        sync: &Resources,
    ) -> Result<(usize, Duration)> {
        let commands = self.commands;
        if commands.is_empty() {
            return Err("missing scheduler command".into());
        }
        let initial =
            worker.publish_ring(self.ring.address() as u32, self.generation, abi::SLOTS)?;
        let start = std::time::Instant::now();
        let mut publications = 0;
        let mut result = Ok(());
        for cmd in commands {
            result = io.send(*cmd);
            publications += 1;
            if result.is_err() || io.reason() != wire::PAUSED {
                break;
            }
        }
        let elapsed = start.elapsed();
        // Always wait for the child, even if validation failed before the
        // first ticket. An idle ticket has a bounded wait in the worker.
        // A transfer which was issued still needs physical completion.
        //
        // The scheduler counts a wave before either queue push. On a
        // TPC-first producer fault there is no MME ticket for that wave.
        // Keep the separate wait for the worker's own terminal state.
        let failure = result.is_err().then(|| io.snapshot());
        let tickets = match failure {
            Some(c) if c.fault == wire::TPC_WAIT_FAULT => partial_tickets(c.count),
            _ => Some(self.expected.unwrap_or_else(|| io.count())),
        };
        let target = tickets.and_then(|n| initial.checked_add(n));
        let drained = worker.drain_ring(self.generation, target.unwrap_or(0), ID + 3, self.bytes);
        if let Err(error) = result {
            let c = failure.unwrap_or_else(|| io.snapshot());
            use std::io::Write;
            let _ = writeln!(
                std::io::stderr().lock(),
                "scheduler failure {error}, private counters {:?}, child {drained:?}",
                sync.all_counters()
            );
            // A failed completion wait can leave compute writes outstanding.
            // The scheduler records the issued count before the ARM writes.
            // Never free memory on an unprovable drain or an ARC exception.
            // A changed generation, reset or different fault cannot
            // retroactively prove the original work complete.
            let mut terminal = c;
            while !failure_drained(c, terminal, sync.all_counters()) {
                std::thread::sleep(Duration::from_millis(100));
                terminal = io.snapshot();
            }
            return Err(error);
        }
        drained?;
        target.ok_or("eDMA dispatch count overflow")?;
        Ok((publications, elapsed))
    }
}

fn partial_tickets(count: u32) -> Option<u32> {
    (1..=abi::SLOTS).contains(&count).then(|| count - 1)
}

fn failure_drained(first: abi::Ctrl, c: abi::Ctrl, counters: [u32; 8]) -> bool {
    // fail() publishes fault before state. Do not accept a torn snapshot
    // or an exception as an ordinary command rejection.
    (first.seq, first.fault, first.count) == (c.seq, c.fault, c.count)
        && c.magic == abi::MAGIC
        && c.abi == abi::ABI
        && c.arc == 0
        && c.ecr | c.eret | c.efa | c.erstatus == 0
        && ((c.fault == 0 && c.state == 2 && c.ack == c.seq) || (c.fault != 0 && c.state == 3))
        && compute_drained(c.fault, c.count, counters)
}

fn compute_drained(fault: u32, count: u32, counters: [u32; 8]) -> bool {
    match fault {
        // V4 can fault after issuing just the producer. No consumer
        // completion is then owed for that wave. Retain an unproven drain.
        21 | wire::MME_WAIT_FAULT | wire::TPC_WAIT_FAULT => {
            if !(1..=abi::SLOTS).contains(&count) {
                return false;
            }
            let m = count - u32::from(fault == wire::TPC_WAIT_FAULT);
            let t = count - u32::from(fault == wire::MME_WAIT_FAULT);
            // Both host owners use initial zero and one atomic eDMA
            // increment per MME ticket. Include unused private SOBs.
            counters == [4 * m, 24 * t, m, m, t, 0, 0, 0]
        }
        // A rejected command or an already completed dispatch. The child
        // is drained separately, including for V2 STEP failures.
        0..=16 | 19..=20 | 24..=25 => true,
        // 22 (retirement), 23 (terminal queues or targets) and 29
        // (credit collection) do not publish a verified terminal trace.
        // Even exact receipts cannot establish the missing queue proof.
        // Also retain on bad initial queues, SOBs, credit state or
        // unknown faults, including ARC exceptions.
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn failed_retirement_never_authorizes_unmapping() {
        let counts = Case::bounded(64, 64).counters(true);
        let c = abi::Ctrl {
            magic: abi::MAGIC,
            abi: abi::ABI,
            state: 3,
            count: 64,
            fault: 21,
            ..Default::default()
        };
        assert!(failure_drained(c, c, counts));
        for changed in [
            abi::Ctrl {
                seq: c.seq + 1,
                ..c
            },
            abi::Ctrl { fault: 24, ..c },
            abi::Ctrl { count: 1, ..c },
        ] {
            assert!(!failure_drained(c, changed, counts));
        }
        for fault in [17, 18, 22, 23, 26, 27, 28, 29, 32, 0xff] {
            let bad = abi::Ctrl { fault, ..c };
            assert!(!failure_drained(bad, bad, counts));
            assert!(!failure_drained(bad, bad, [0; 8]));
        }
        for bad in [
            abi::Ctrl { state: 2, ..c },
            abi::Ctrl { fault: 0, ..c },
            abi::Ctrl { ecr: 1, ..c },
            abi::Ctrl { erstatus: 1, ..c },
            abi::Ctrl { eret: 1, ..c },
            abi::Ctrl { efa: 1, ..c },
            abi::Ctrl { magic: 0, ..c },
            abi::Ctrl { arc: 1, ..c },
        ] {
            assert!(!failure_drained(bad, bad, counts));
        }
    }

    #[test]
    fn tpc_first_wait_charges_only_preceding_dma_tickets() {
        assert_eq!(partial_tickets(0), None);
        for n in 1..=abi::SLOTS {
            assert_eq!(partial_tickets(n), Some(n - 1));
        }
        assert_eq!(partial_tickets(abi::SLOTS + 1), None);
        assert_eq!(partial_tickets(u32::MAX), None);
    }

    #[test]
    fn failed_edge_wait_retains_partial_wave() {
        for (fault, m, t) in [(wire::MME_WAIT_FAULT, 7, 6), (wire::TPC_WAIT_FAULT, 6, 7)] {
            let counts = [4 * m, 24 * t, m, m, t, 0, 0, 0];
            assert!(compute_drained(fault, 7, counts));
            assert!(!compute_drained(fault, 0, counts));
            assert!(!compute_drained(fault, 65, counts));
            for i in 0..8 {
                let mut stale = counts;
                stale[i] ^= 1;
                assert!(!compute_drained(fault, 7, stale));
            }
        }
    }

    #[test]
    fn failed_wait_retains_owner_until_exact_compute_receipts() {
        let expected = Case::bounded(64, 64).counters(true);
        assert!(compute_drained(21, 64, expected));
        assert!(!compute_drained(21, 0, [0; 8]));
        assert!(!compute_drained(21, u32::MAX, expected));
        assert!(!compute_drained(0xff, 64, expected));
        for i in 0..8 {
            for value in [expected[i].wrapping_sub(1), expected[i] + 1] {
                let mut actual = expected;
                actual[i] = value;
                assert!(!compute_drained(21, 64, actual));
            }
        }
    }
}
