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
        if commands.is_empty() {
            return Err("missing scheduler command".into());
        }
        let initial = worker.publish_ring(self.ring.address() as u32, self.generation)?;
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
        let drained = worker.drain_ring(
            self.generation,
            initial + case.expected().0,
            ID + 3,
            TRANSFER,
        );
        if let Err(error) = result {
            let c = io.snapshot();
            eprintln!(
                "scheduler failure {error}, private counters {:?}, child {drained:?}",
                sync.all_counters()
            );
            // A failed completion wait can leave compute writes outstanding.
            // The scheduler records the issued count before the ARM writes.
            // Never free memory on an unprovable drain or an ARC exception.
            while !compute_drained(c.fault, c.count, sync.all_counters()) {
                std::thread::sleep(Duration::from_millis(100));
            }
            return Err(error);
        }
        drained?;
        Ok((publications, elapsed))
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

fn compute_drained(fault: u32, count: u32, counters: [u32; 8]) -> bool {
    match fault {
        // The only scheduler failure between an ARM and observed completion.
        21 => {
            (1..=abi::SLOTS).contains(&count)
                && counters[..2] == [4 * count, 24 * count]
                && counters[2] == count
                && counters[4] == count
        }
        // A rejected command or an already completed dispatch. The child
        // is drained separately, including for V2 STEP failures.
        0..=20 | 22..=29 => true,
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn failed_wait_retains_owner_until_exact_compute_receipts() {
        let expected = Case::bounded(64, 64).counters(true);
        assert!(compute_drained(21, 64, expected));
        assert!(!compute_drained(21, 0, [0; 8]));
        assert!(!compute_drained(21, u32::MAX, expected));
        assert!(!compute_drained(0xff, 64, expected));
        for i in [0, 1, 2, 4] {
            for value in [expected[i] - 1, expected[i] + 1] {
                let mut actual = expected;
                actual[i] = value;
                assert!(!compute_drained(21, 64, actual));
            }
        }
    }
}
