// SPDX-License-Identifier: MIT OR Apache-2.0
//! Host-to-card transfers that run while the caller goes on. The list owns
//! each buffer from the call that starts its transfer until the completion
//! group has passed its target, so nobody can write or unmap it meanwhile.
//!
//! The transfer queue is force-ordered: its counter reaches a target only
//! after every earlier transfer. [Credits] leaves one of its slots free.
use super::*;
use crate::runtime::pinned::{MAX_BYTES, UploadBuffer};
use std::collections::VecDeque;
use std::fmt;

/// Bytes in each staging half of [Session::upload_pieces]. Measured against
/// 1, 2 and 4 MiB on HL-225.
pub(in crate::runtime) const PIECE: u64 = 512 << 10;
const _: () = assert!(2 * PIECE <= STAGING && MAX_BYTES <= STAGING);

/// Why [DagSession::upload_from](crate::runtime::dag::DagSession::upload_from)
/// did not start a transfer.
#[derive(Debug)]
pub struct UploadError {
    buffer: Option<UploadBuffer>,
    error: Box<dyn std::error::Error>,
}

impl UploadError {
    pub(in crate::runtime) fn refused(
        buffer: UploadBuffer,
        error: Box<dyn std::error::Error>,
    ) -> Self {
        Self {
            buffer: Some(buffer),
            error,
        }
    }

    pub(in crate::runtime) fn failed(error: Box<dyn std::error::Error>) -> Self {
        Self {
            buffer: None,
            error,
        }
    }

    /// The unchanged buffer of a refused request. `None` after a failed
    /// transfer, when the session is tainted and keeps the buffer.
    pub fn into_buffer(self) -> Option<UploadBuffer> {
        self.buffer
    }
}

impl fmt::Display for UploadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.error.fmt(f)
    }
}

impl std::error::Error for UploadError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        self.error.source()
    }
}

/// The transfer queue. Implemented by [Link] and by a model in the tests.
trait Queue {
    /// Start one transfer, after waiting for a free slot if there is none.
    /// Returns its target.
    fn start(&mut self, transfer: Transfer) -> Result<u64>;
    /// Return only after every transfer up to `target` has completed.
    fn wait(&mut self, target: u64) -> Result<()>;
    /// Update [Self::reached] without waiting.
    fn poll(&mut self) -> Result<()>;
    /// All transfers up to this target are known to be complete.
    fn reached(&self) -> u64;
}

struct Pending {
    target: u64,
    dst: Span,
    buffer: UploadBuffer,
}

#[derive(Default)]
struct List {
    /// In flight, oldest first.
    pending: VecDeque<Pending>,
    /// Complete, but not yet given back.
    done: VecDeque<UploadBuffer>,
    /// Buffers of transfers that did not start normally.
    kept: Vec<UploadBuffer>,
}

impl List {
    fn collect(&mut self, reached: u64) {
        while self.pending.front().is_some_and(|p| p.target <= reached) {
            self.done.extend(self.pending.pop_front().map(|p| p.buffer));
        }
    }

    fn wait(&mut self, queue: &mut impl Queue, target: u64) -> Result<()> {
        queue.wait(target)?;
        self.collect(queue.reached());
        Ok(())
    }

    /// Wait for the last transfer that writes into `span`.
    fn finish_to(&mut self, queue: &mut impl Queue, span: Span) -> Result<()> {
        match self.pending.iter().rfind(|p| p.dst.overlaps(span)) {
            Some(p) => {
                let target = p.target;
                self.wait(queue, target)
            }
            None => Ok(()),
        }
    }

    /// `dst` is not longer than the buffer.
    fn send(&mut self, queue: &mut impl Queue, dst: Span, buffer: UploadBuffer) -> Result<()> {
        let started = self.finish_to(queue, dst).and_then(|()| {
            queue.start(Transfer {
                src: buffer.device_address(),
                dst: dst.address(),
                bytes: u32::try_from(dst.bytes())?,
            })
        });
        match started {
            Ok(target) => {
                self.pending.push_back(Pending {
                    target,
                    dst,
                    buffer,
                });
                self.collect(queue.reached());
                Ok(())
            }
            Err(e) => {
                self.kept.push(buffer);
                Err(e)
            }
        }
    }

    fn next(&mut self, queue: &mut impl Queue) -> Result<Option<UploadBuffer>> {
        if let (true, Some(p)) = (self.done.is_empty(), self.pending.front()) {
            let target = p.target;
            self.wait(queue, target)?;
        }
        Ok(self.done.pop_front())
    }
}

/// Upload buffers held by a session, and the slots of their transfers.
#[derive(Default)]
pub(in crate::runtime) struct Uploads {
    list: List,
    /// Present while transfers are in flight.
    credits: Option<Credits>,
}

struct Link<'a> {
    credits: &'a mut Credits,
    port: &'a mut Port,
    dev: &'a Device,
}

impl Queue for Link<'_> {
    fn start(&mut self, transfer: Transfer) -> Result<u64> {
        let mut ccb = self.port.builder()?;
        ccb.pdma(Direction::HostToDevice, self.port.completion(), &[transfer])?;
        let words = ccb.finish()?;
        self.credits.issue(self.port, self.dev, &words, 1)?;
        Ok(self.credits.published())
    }

    fn wait(&mut self, target: u64) -> Result<()> {
        self.credits.wait(self.port, self.dev, target)?;
        Ok(())
    }

    fn poll(&mut self) -> Result<()> {
        self.credits.poll(self.port, self.dev)
    }

    fn reached(&self) -> u64 {
        self.credits.observed()
    }
}

/// Copy `src` into two staging halves in turn and send each from there.
///
/// # Safety
/// `host` is valid for writes of two pieces, which only the transfers started
/// here read. After an error the caller waits for them.
unsafe fn send_pieces(
    queue: &mut impl Queue,
    host: *mut u8,
    device: u64,
    dst: Span,
    src: &[u8],
) -> Result<()> {
    let mut last = [0; 2];
    for (i, part) in src.chunks(PIECE as usize).enumerate() {
        let half = i % 2;
        let at = half as u64 * PIECE;
        queue.wait(last[half])?;
        // SAFETY: `part` fits one half, and its last transfer has completed.
        unsafe {
            ptr::copy_nonoverlapping(part.as_ptr(), host.add(at as usize), part.len());
        }
        last[half] = queue.start(Transfer {
            src: device + at,
            dst: dst.subspan(i as u64 * PIECE, part.len() as u64)?.address(),
            bytes: u32::try_from(part.len())?,
        })?;
    }
    queue.wait(last[0].max(last[1]))
}

impl Session {
    fn with_uploads<T>(
        &mut self,
        run: impl FnOnce(&mut List, &mut Link<'_>) -> Result<T>,
    ) -> Result<T> {
        let Uploads { list, credits } = &mut self.uploads;
        let current = match credits {
            Some(current) => current,
            None => credits.insert(Credits::new(self.tx.state)?),
        };
        // Both stay set if `run` fails or panics, because the credits hold
        // the target that a close must still reach.
        self.dev.uploading.set(true);
        let value = run(
            list,
            &mut Link {
                credits: current,
                port: &mut self.tx,
                dev: &self.dev,
            },
        )?;
        if list.pending.is_empty() {
            *credits = None;
            self.dev.uploading.set(false);
        }
        Ok(value)
    }

    pub(in crate::runtime) fn upload_from(
        &mut self,
        dst: Span,
        buffer: UploadBuffer,
    ) -> Result<()> {
        self.with_uploads(|list, link| list.send(link, dst, buffer))
    }

    pub(in crate::runtime) fn upload_buffers(
        &mut self,
        count: usize,
        bytes: u64,
    ) -> Result<Vec<UploadBuffer>> {
        // Every later step relies on ordered completions.
        Credits::new(self.tx.state)?;
        self.dev.upload_buffers(count, bytes)
    }

    /// Whether `dst` can be the target of `buffer`.
    pub(in crate::runtime) fn check_upload(&self, dst: Span, buffer: &UploadBuffer) -> Result<()> {
        self.owned(dst)?;
        if !buffer.belongs_to(&self.dev.lent) {
            return Err("upload buffer of another session".into());
        }
        if dst.bytes() > buffer.len() as u64 {
            return Err("upload is longer than its buffer".into());
        }
        Ok(())
    }

    /// Wait until all uploads are on the card.
    pub(in crate::runtime) fn finish_uploads(&mut self) -> Result<()> {
        match self.uploads.list.pending.back() {
            Some(last) => {
                let target = last.target;
                self.with_uploads(|list, link| list.wait(link, target))
            }
            None => Ok(()),
        }
    }

    /// Wait until all uploads into `span` are on the card.
    pub(in crate::runtime) fn finish_uploads_to(&mut self, span: Span) -> Result<()> {
        if self.uploads.list.pending.is_empty() {
            return Ok(());
        }
        self.with_uploads(|list, link| list.finish_to(link, span))
    }

    /// Buffers of finished uploads, oldest first, without waiting.
    pub(in crate::runtime) fn uploaded(&mut self) -> Result<Vec<UploadBuffer>> {
        if !self.uploads.list.pending.is_empty() {
            self.with_uploads(|list, link| {
                link.poll()?;
                list.collect(link.reached());
                Ok(())
            })?;
        }
        Ok(self.uploads.list.done.drain(..).collect())
    }

    /// The oldest buffer that has not been given back, after its transfer.
    pub(in crate::runtime) fn wait_uploaded(&mut self) -> Result<Option<UploadBuffer>> {
        if self.uploads.list.pending.is_empty() {
            return Ok(self.uploads.list.done.pop_front());
        }
        self.with_uploads(|list, link| list.next(link))
    }

    /// Before a close: let every started transfer end, also after an error,
    /// and drop the buffers. The error reports a late or unexpected end. All
    /// transfers have ended in that case too.
    pub(in crate::runtime) fn drop_uploads(&mut self) -> Result<()> {
        let drained = match self.uploads.credits.take() {
            Some(mut credits) => credits.settle(&mut self.tx, &self.dev),
            None => Ok(()),
        };
        self.dev.uploading.set(false);
        self.uploads.list = List::default();
        drained
    }

    /// [Self::upload] with two staging halves in turn: the CPU copies into
    /// one half while the card reads the other.
    pub(in crate::runtime) fn upload_pieces(&mut self, dst: Span, src: &[u8]) -> Result<()> {
        if src.len() as u64 <= PIECE || dst.bytes() != src.len() as u64 {
            return self.upload(dst, src);
        }
        self.owned(dst)?;
        self.finish_uploads()?;
        // The stock queue is ordered. Without that, use one transfer at a time.
        let Ok(mut credits) = Credits::new(self.tx.state) else {
            return self.upload(dst, src);
        };
        let mut link = Link {
            credits: &mut credits,
            port: &mut self.tx,
            dev: &self.dev,
        };
        let info = &self.staging.info;
        // SAFETY: acquisition mapped STAGING bytes for the owner's lifetime,
        // which hold both halves. No other transfer uses them now.
        let result = unsafe {
            send_pieces(
                &mut link,
                info.host_address.cast(),
                info.device_address,
                dst,
                src,
            )
        };
        let drained = credits.settle(&mut self.tx, &self.dev);
        Device::combine(result, drained)
    }
}

#[cfg(test)]
#[path = "uploads/tests.rs"]
mod tests;
