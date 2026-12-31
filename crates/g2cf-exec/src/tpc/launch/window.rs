// SPDX-License-Identifier: MIT OR Apache-2.0
//! Keep several reviewed entry points in one immutable instruction window.
use super::*;
mod packing;
pub use packing::WindowPacking;

/// A fixed layout of position-independent Gaudi 2 TPC programs.
///
/// A window shares the prefetch and storage. Each entry keeps its own tensor
/// and argument checks. The caller must have reviewed **each** pinned text
/// for execution at the proposed offset. All branch targets, loop exits and
/// termination paths must stay in that text. A digest cannot prove this.
///
/// Stage any one entry once. Use the resulting handle with each of the
/// entries in the same window. Bind the window only once in the DAG's
/// kernel list. Request [Cache::Prefetch] at every change of entry. An
/// ordered list can omit that fetch when all required workers still
/// have the same window. At a fixed start of rank zero this includes
/// workers that sat out one or more intervening launches. Use
/// [Self::with_growth_prefetch] to fetch again on growth.
///
/// If any member uses lookup tables, all entries require a verified H6
/// image in the session. Even a plain entry in that window cannot use
/// the standalone launch path without H6.
///
/// ```
/// use g2cf_exec::{kernel::Kernel, packets::PacketError,
///     tpc::{BF16_ADD, KernelWindow, U32_ROUTE}};
///
/// fn image(add: &[u8], route: &[u8]) -> Result<Vec<u8>, PacketError> {
///     let add = BF16_ADD.authenticate(Kernel::binary(add)?)?;
///     let route = U32_ROUTE.authenticate(Kernel::binary(route)?)?;
///     let window = KernelWindow::new(&[(0, &add), (1024, &route)])?;
///     let first = window.entry(&add)?;
///     let second = window.entry(&route)?;
///     assert_eq!(first.image(), second.image());
///     Ok(first.image())
/// }
/// ```
pub struct KernelWindow {
    text: Box<[u8]>,
    digest: [u8; 48],
    entries: Vec<([u8; 48], u32)>,
    needs_h6: bool,
    fetch: Fetch,
    prefetch_on_growth: bool,
}

impl KernelWindow {
    /// Supply at least two distinct texts in increasing byte-offset order,
    /// starting at zero. Offsets must be 128-byte aligned. Every entry
    /// must have the same H6 requirement. The entire layout must fit in
    /// the first 32 KiB. Absolute jumps are rejected. All gaps and the
    /// rest of the slot are zeroed.
    pub fn new(kernels: &[(u32, &Authenticated<'_>)]) -> Result<Self, Error> {
        Self::build(kernels, false)
    }

    /// Accept mixed local-memory requirements and up to 64 KiB of code.
    /// Use the same placement and relocation rules as [Self::new].
    ///
    /// This is opt-in because crossing 32 KiB doubles the bytes prefetched
    /// and a single lookup entry requires verified H6 state for **all**
    /// members. Each launch still programs its own local-memory mode.
    pub fn extended(kernels: &[(u32, &Authenticated<'_>)]) -> Result<Self, Error> {
        Self::build(kernels, true)
    }

    /// Re-fetch on growth even if earlier launches in this ordered list
    /// covered all required workers. Use this control to measure reuse.
    #[must_use]
    pub fn with_growth_prefetch(mut self) -> Self {
        self.prefetch_on_growth = true;
        self
    }

    fn build(kernels: &[(u32, &Authenticated<'_>)], extended: bool) -> Result<Self, Error> {
        let half = KERNEL_BYTES as usize / 2;
        let limit = if extended { 2 * half } else { half };
        if kernels.len() < 2 || kernels.len() > limit / 128 {
            return Err(Error::Length);
        }
        let mut entries = Vec::with_capacity(kernels.len());
        let mut text = Vec::new();
        let needs_h6 = kernels.iter().any(|(_, k)| k.needs_h6);
        let mut fetch = Fetch::Half;
        for &(offset, k) in kernels {
            let start = offset as usize;
            let body = k.kernel.text();
            if !offset.is_multiple_of(128) {
                return Err(Error::Alignment);
            }
            if (text.is_empty() && start != 0)
                || start < text.len()
                || start.checked_add(body.len()).is_none_or(|end| end > limit)
            {
                return Err(Error::Address);
            }
            if k.entry.is_some()
                || super::super::scan::has_absolute_jump(body)
                || (!extended && k.needs_h6 != needs_h6)
                || entries.iter().any(|&(id, _)| id == k.digest())
            {
                return Err(Error::Job);
            }
            if matches!(k.fetch, Fetch::Full) || start + body.len() > half {
                fetch = Fetch::Full;
            }
            text.resize(start, 0);
            text.extend_from_slice(body);
            entries.push((k.digest(), offset));
        }
        Ok(Self {
            digest: sha384(&text),
            text: text.into_boxed_slice(),
            entries,
            needs_h6,
            fetch,
            prefetch_on_growth: false,
        })
    }

    /// Byte offset of a member's first instruction. Check placement before staging.
    pub fn offset_of(&self, kernel: &Authenticated<'_>) -> Result<u32, Error> {
        if kernel.entry.is_some() || (kernel.needs_h6 && !self.needs_h6) {
            return Err(Error::Job);
        }
        self.entries
            .iter()
            .find(|(id, _)| *id == kernel.digest())
            .map(|&(_, offset)| offset)
            .ok_or(Error::Job)
    }

    /// Bind a previously authenticated member to this window. The handle
    /// carries the digest of the combined text and the original contract.
    pub fn entry<'a>(&'a self, kernel: &Authenticated<'a>) -> Result<Authenticated<'a>, Error> {
        let offset = self.offset_of(kernel)?;
        let mut spec = kernel.spec;
        spec.text_sha384 = self.digest;
        Ok(Authenticated {
            kernel: Kernel::binary(&self.text)?,
            spec,
            fetch: if matches!(kernel.fetch, Fetch::Full) {
                Fetch::Full
            } else {
                self.fetch
            },
            needs_h6: self.needs_h6,
            small_vlm: kernel.small_vlm,
            prefetch_on_growth: self.prefetch_on_growth,
            slice: kernel.slice,
            entry: Some(offset),
        })
    }
}

// The owner must have exclusive use of these workers for this entire
// ordered list. No other list may replace a worker's code in the middle.
// At a fixed start of rank zero, shrinking the active prefix leaves the
// fetched window intact on idle workers. Those workers cannot inherit
// intervening tensor register writes.
#[derive(Default)]
pub(crate) struct LaunchSequence<'a> {
    previous: Option<&'a Launch>,
    covered: u32,
}

impl<'a> LaunchSequence<'a> {
    pub(crate) fn append(&mut self, t: &'a Launch, words: &mut Vec<u32>) -> Result<(), Error> {
        self.append_with_bases(t, words, None).map(|_| ())
    }

    pub(crate) fn append_with_bases(
        &mut self,
        t: &'a Launch,
        words: &mut Vec<u32>,
        bases: Option<&crate::packets::dag::DynamicBaseLayout>,
    ) -> Result<bool, Error> {
        let mut covered = t.active_boxes();
        let used = if let Some(p) = self.previous {
            let reuse = p.entry.is_some()
                && t.entry.is_some()
                && p.code == t.code
                && p.digest == t.digest
                && (p.context[15] & 0xff) == 0
                && (t.context[15] & 0xff) == 0
                && !p.prefetch_on_growth
                && !t.prefetch_on_growth;
            let (prog, used) = if reuse {
                let res = t.program_after_covered_with_bases(p, self.covered, bases)?;
                covered = covered.max(self.covered);
                res
            } else {
                t.program_after_covered_with_bases(p, p.active_boxes(), bases)?
            };
            words.extend(prog);
            used
        } else {
            let (prog, used) = t.program_with_bases(bases)?;
            words.extend(prog);
            used
        };
        self.covered = covered;
        self.previous = Some(t);
        Ok(used)
    }
}
