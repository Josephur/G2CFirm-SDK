// SPDX-License-Identifier: MIT OR Apache-2.0
//! Checked byte exchanges within one device. Keep the entire pool, owner
//! and completion window until the caller finishes using the queue.
use super::super::{Images, Profile, inventory, v5};
use super::{Bound, Cluster, Copy, Device, Result, Session, Transfers, n};
use crate::collective::LocalExchange;

const _: () = assert!(LocalExchange::MAX_BYTES as u64 <= crate::runtime::STAGING);

/// Sequential, local-only exchanges for [Profile::with_exchange].
/// Hosts provide and receive packed byte slices. All intermediate
/// forwarding uses the network eDMAs, without posting a NIC request.
pub struct ExchangeQueue<'a> {
    session: &'a mut Session,
    io: Transfers,
    bound: Bound,
    failed: bool,
}

impl Profile {
    /// Open an exclusive single-device exchange queue. Select either
    /// [Self::Collective] or [Self::StockNic] with `copy: true`.
    /// Pass the maximum [LocalExchange::arena_bytes] of the intended
    /// plans. Every invocation checks the entire arena including unused
    /// space. The original validation and staging modes are unchanged.
    pub fn with_exchange<T>(
        self,
        arena_bytes: usize,
        f: impl FnOnce(&mut ExchangeQueue<'_>) -> Result<T>,
    ) -> Result<T> {
        if !self.copy() {
            return Err("local exchanges require three physical NCP2 workers".into());
        }
        if !(4096..=LocalExchange::MAX_BYTES).contains(&arena_bytes)
            || !arena_bytes.is_multiple_of(4096)
        {
            return Err("invalid exchange arena capacity".into());
        }
        let mut session = Session::acquire_sized(
            Images::Collective(self),
            arena_bytes as u64,
            v5::SHARED_BYTES,
        )?;
        let result = (|| {
            self.discover(&session.dev)?;
            let io = if self.local() {
                Transfers::direct(&mut session)?
            } else {
                Transfers::Stock
            };
            let bound = Cluster::discover(&session.dev, true)?.bind(&mut session)?;
            let mut q = ExchangeQueue {
                session: &mut session,
                io,
                bound,
                failed: false,
            };
            let result = f(&mut q);
            if q.failed {
                return result.and_then(|_| Err("failed local exchange cannot be reused".into()));
            }
            let close = q.bound.close(q.session);
            drop(q.io);
            Device::combine(result, close.and_then(|()| inventory(&session.dev)))
        })();
        session.dev.finish(result)
    }
}

impl ExchangeQueue<'_> {
    /// Number of complete three-worker requests left in the short SOB
    /// window. Check against [LocalExchange::copies] before submitting.
    pub fn remaining_copies(&self) -> u32 {
        if self.failed {
            0
        } else {
            n::MAX_PULSES.saturating_sub(self.bound.pulses)
        }
    }

    /// Run one exchange. Invalid sizes, insufficient capacity and exhausted
    /// receipts are refused before staging. Any transfer or verification
    /// error closes admission for the rest of the session.
    pub fn run(&mut self, plan: &LocalExchange, inputs: &[&[u8]]) -> Result<Vec<Vec<u8>>> {
        if plan.copies() > self.remaining_copies() {
            return Err("local exchange exceeds remaining proof budget".into());
        }
        let before = plan.seed(self.session.hbm.bytes().try_into()?, inputs)?;
        self.failed = true;
        let start = self.bound.pulses;
        self.bound.load(self.session, &mut self.io, &before)?;
        for step in plan.steps() {
            // The V3 context identifies a generation in the result only.
            // It never changes the LIN_DMA address or control bits.
            let tag = (self.bound.generation % 128) as u8;
            let copy = Copy::at(
                &self.bound.owner,
                self.bound.producer(),
                step.src,
                step.dst,
                step.bytes,
                tag,
            )?;
            self.bound.issue(&copy)?;
        }
        if self.bound.pulses != start + plan.copies() || self.bound.generation != self.bound.pulses
        {
            return Err("local exchange generation mismatch".into());
        }
        let actual = self.bound.read(self.session, &mut self.io)?;
        let result = plan.verify(before, &actual)?;
        self.failed = false;
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn invalid_profile_or_pool_refused_before_open() {
        for profile in [
            Profile::StockNetwork,
            Profile::StockNic { copy: false },
            Profile::Collective { copy: false },
        ] {
            assert!(
                profile
                    .with_exchange::<()>(4096, |_| panic!())
                    .unwrap_err()
                    .to_string()
                    .contains("physical NCP2")
            );
        }
        for n in [0, 1, 4097, LocalExchange::MAX_BYTES + 4096, usize::MAX] {
            assert!(
                Profile::Collective { copy: true }
                    .with_exchange::<()>(n, |_| panic!())
                    .unwrap_err()
                    .to_string()
                    .contains("capacity")
            );
        }
    }
}
