// SPDX-License-Identifier: MIT OR Apache-2.0
//! Card-to-host reads in pieces. Two halves of the pinned staging buffer
//! take turns: while one transfer runs, the CPU consumes the other half and
//! poisons it for the transfer after next. At most one transfer is in flight.
use super::*;
use std::any::Any;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};

/// Bytes in each staging half. The CPU spends most of a read in memory, so
/// both halves should stay in cache.
pub(in crate::runtime) const PIECE: u64 = 1 << 20;
const _: () = assert!(2 * PIECE <= STAGING);

type Error = Box<dyn std::error::Error>;

enum Cause {
    Error(Error),
    Panic(Box<dyn Any + Send>),
}

/// Why a read stopped. Nothing is in flight unless `transfer` is set.
pub(in crate::runtime) struct Stop {
    /// A transfer failed, so the session can no longer be trusted. An error
    /// or panic of the consumer alone leaves it usable.
    transfer: bool,
    cause: Cause,
}

impl Stop {
    fn transfer(error: Error) -> Self {
        Self {
            transfer: true,
            cause: Cause::Error(error),
        }
    }

    /// Call `taint` after a failed transfer, then return the error or
    /// continue the consumer's panic.
    pub(in crate::runtime) fn settle(self, taint: impl FnOnce()) -> Error {
        if self.transfer {
            taint();
        }
        match self.cause {
            Cause::Error(error) => error,
            Cause::Panic(payload) => resume_unwind(payload),
        }
    }
}

/// Two host buffers and one queue. Implemented by [Session] and by a model
/// in the tests.
trait Halves {
    /// Overwrite the first `len` bytes of an idle half.
    fn poison(&mut self, half: usize, len: usize);
    /// Start one transfer into an idle, poisoned half.
    fn start(&mut self, half: usize, source: Span) -> Result<()>;
    /// Wait for the started transfer. Returns only once it has completed.
    fn finish(&mut self) -> Result<()>;
    /// The first `len` bytes of an idle half.
    fn bytes(&self, half: usize, len: usize) -> &[u8];
}

/// Pass `src` to `consume` in ascending pieces of [PIECE] bytes. Only the
/// last one can be shorter.
fn read<P: Halves>(
    port: &mut P,
    src: Span,
    mut consume: impl FnMut(&[u8]) -> Result<()>,
) -> std::result::Result<(), Stop> {
    let piece = |i: u64| {
        let offset = i * PIECE;
        let left = src.bytes().checked_sub(offset).filter(|&n| n > 0)?;
        // Inside `src`, so this cannot fail.
        src.subspan(offset, left.min(PIECE)).ok()
    };
    let len = |span: Span| span.bytes() as usize;
    let Some(mut now) = piece(0) else {
        return Err(Stop::transfer("empty read".into()));
    };
    port.poison(0, len(now));
    port.start(0, now).map_err(Stop::transfer)?;
    if let Some(next) = piece(1) {
        port.poison(1, len(next));
    }
    for i in 0.. {
        let half = (i % 2) as usize;
        port.finish().map_err(Stop::transfer)?;
        let next = piece(i + 1);
        if let Some(next) = next {
            port.start(1 - half, next).map_err(Stop::transfer)?;
        }
        // A panic must not leave a transfer behind that writes to staging.
        let part = port.bytes(half, len(now));
        let stopped = match catch_unwind(AssertUnwindSafe(|| consume(part))) {
            Ok(Ok(())) => None,
            Ok(Err(error)) => Some(Cause::Error(error)),
            Err(payload) => Some(Cause::Panic(payload)),
        };
        if let Some(cause) = stopped {
            let drained = if next.is_some() {
                port.finish()
            } else {
                Ok(())
            };
            return Err(match (drained, cause) {
                (Ok(()), cause) => Stop {
                    transfer: false,
                    cause,
                },
                (Err(drain), Cause::Error(error)) => {
                    Stop::transfer(format!("{drain}, after the reader failed: {error}").into())
                }
                (Err(_), cause) => Stop {
                    transfer: true,
                    cause,
                },
            });
        }
        let Some(next) = next else { break };
        if let Some(after) = piece(i + 2) {
            port.poison(half, len(after));
        }
        now = next;
    }
    Ok(())
}

impl Halves for Session {
    fn poison(&mut self, half: usize, len: usize) {
        assert!(half < 2 && len as u64 <= PIECE);
        // SAFETY: acquisition mapped STAGING bytes, which hold both halves.
        // This half has no transfer in flight and no borrow. Every byte that
        // the next transfer should write is overwritten, so a missing or
        // short one cannot pass off older contents as its result.
        unsafe {
            let host = self.staging.info.host_address.cast::<u8>();
            ptr::write_bytes(host.add(half * PIECE as usize), 0xd3, len);
        }
    }

    fn start(&mut self, half: usize, source: Span) -> Result<()> {
        assert!(half < 2 && source.bytes() <= PIECE);
        let mut ccb = self.rx.builder()?;
        let transfer = Transfer {
            src: source.address(),
            dst: self.staging.info.device_address + half as u64 * PIECE,
            bytes: source.bytes() as u32,
        };
        ccb.pdma(Direction::DeviceToHost, self.rx.completion(), &[transfer])?;
        let words = ccb.finish()?;
        self.rx.publish(&self.dev, &words)?;
        Ok(())
    }

    fn finish(&mut self) -> Result<()> {
        // The queue was idle before the one started transfer.
        let target = self.rx.state.current_value.checked_add(1);
        let target = target.ok_or("CG wrap")?;
        self.rx.wait_through(&self.dev, target, target)?;
        Ok(())
    }

    fn bytes(&self, half: usize, len: usize) -> &[u8] {
        assert!(half < 2 && len as u64 <= PIECE);
        // SAFETY: the range is mapped and initialized. Its transfer has
        // completed, wait_through issued the CPU fence, and the next write
        // to this half needs this borrow to end.
        unsafe {
            let host = self.staging.info.host_address.cast::<u8>();
            std::slice::from_raw_parts(host.add(half * PIECE as usize), len)
        }
    }
}

/// First use of a new vector's 4 KiB pages takes most of a large read, so
/// ask for 2 MiB pages. Only a hint. From 32 MiB the default allocator maps
/// each vector on its own, so the hint ends with the vector.
fn advise_huge_pages(out: &Vec<u8>) {
    const HUGE: usize = 2 << 20;
    const MADV_HUGEPAGE: std::ffi::c_int = 14;
    unsafe extern "C" {
        fn madvise(
            at: *mut std::ffi::c_void,
            len: usize,
            advice: std::ffi::c_int,
        ) -> std::ffi::c_int;
    }
    if out.capacity() < 32 << 20 {
        return;
    }
    let skip = out.as_ptr().align_offset(HUGE);
    let len = out.capacity().saturating_sub(skip) / HUGE * HUGE;
    if len > 0 {
        // SAFETY: whole pages inside this live allocation. The advice never
        // changes their contents, and a refusal needs no handling.
        unsafe { madvise(out.as_ptr().add(skip).cast_mut().cast(), len, MADV_HUGEPAGE) };
    }
}

impl Session {
    /// Pass an owned range to `consume` in pieces. See [read].
    pub(in crate::runtime) fn read_pieces(
        &mut self,
        src: Span,
        consume: impl FnMut(&[u8]) -> Result<()>,
    ) -> std::result::Result<(), Stop> {
        self.owned(src).map_err(Stop::transfer)?;
        self.finish_uploads_to(src).map_err(Stop::transfer)?;
        read(self, src, consume)
    }

    /// Read an owned range into a new vector.
    pub(in crate::runtime) fn read_vec(&mut self, src: Span) -> std::result::Result<Vec<u8>, Stop> {
        let len = usize::try_from(src.bytes())
            .map_err(|_| Stop::transfer("download size overflow".into()))?;
        let mut out = Vec::with_capacity(len);
        advise_huge_pages(&out);
        self.read_pieces(src, |part| {
            out.extend_from_slice(part);
            Ok(())
        })?;
        Ok(out)
    }
}

#[cfg(test)]
#[path = "reads/tests.rs"]
mod tests;
