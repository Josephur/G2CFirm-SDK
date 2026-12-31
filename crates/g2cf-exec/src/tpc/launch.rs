// SPDX-License-Identifier: MIT OR Apache-2.0
//! Checked, single-WD launches for the stock Gaudi 2 compute TPC group.
//! All shapes and strides use elements, fastest dimension first. Only
//! explicitly authenticated 32-bit index kernels can enter this encoder.

use super::{Fetch, KERNEL_BYTES, StaleAddress, TPCS, encode, hazard};
use crate::{
    arena::{Arena, CACHE_LINE, Span},
    kernel::Kernel,
    packets::PacketError as Error,
};
use g2cf_proto::crypto::sha384;

const MAX_TENSORS: usize = 16;
const MAX_SCALARS: usize = 32;

pub use g2cf_proto::tpc_indirect::Element;
mod typed;
mod window;
pub use typed::{TypedBinding, TypedPlan};
pub(crate) use window::LaunchSequence;
pub use window::{KernelWindow, WindowPacking};

/// Slot order, access and format are part of the trusted kernel contract.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Operand {
    Input(Element),
    Output(Element),
}

impl Operand {
    pub(crate) fn element(self) -> Element {
        match self {
            Self::Input(t) | Self::Output(t) => t,
        }
    }

    pub(crate) fn writes(self) -> bool {
        matches!(self, Self::Output(_))
    }
}

/// A view starting at the first byte of a caller-owned buffer. Trailing
/// inactive dimensions use size one and stride zero. No negative strides,
/// broadcast writes, overlapping rows or 44-bit indexing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tensor {
    pub buffer: Span,
    pub size: [u32; 5],
    pub stride: [u32; 5],
}

impl Tensor {
    /// Set canonical strides for a dense 1–5D view. The launch checks the
    /// required capacity against the format in the kernel contract.
    pub fn dense(buffer: Span, dims: &[u32]) -> Result<Self, Error> {
        if !(1..=5).contains(&dims.len()) || dims.contains(&0) {
            return Err(Error::Length);
        }
        let mut tensor = Self {
            buffer,
            size: [1; 5],
            stride: [0; 5],
        };
        let mut step = 1u32;
        for (i, &dim) in dims.iter().enumerate() {
            tensor.size[i] = dim;
            if dim > 1 || i == 0 {
                tensor.stride[i] = step;
            }
            step = step.checked_mul(dim).ok_or(Error::Length)?;
        }
        Ok(tensor)
    }

    fn footprint(self, kind: Element) -> Result<Span, Error> {
        if !self.buffer.address().is_multiple_of(CACHE_LINE) {
            return Err(Error::Alignment);
        }
        if self.stride[0] != 1 {
            return Err(Error::Job);
        }
        // Last reachable element plus one. Include row padding between
        // accessed rows, never charge an unaccessed gap after the last row.
        let mut end = 1u64;
        for (i, (dim, step)) in self.size.into_iter().zip(self.stride).enumerate() {
            if dim == 0 || dim > i32::MAX as u32 || step > i32::MAX as u32 {
                return Err(Error::Length);
            }
            if dim == 1 && i != 0 && step != 0 {
                return Err(Error::Job);
            }
            if dim > 1 {
                if u64::from(step) < end {
                    return Err(Error::Job);
                }
                end = end
                    .checked_add(u64::from(dim - 1) * u64::from(step))
                    .filter(|&n| n <= i32::MAX as u64)
                    .ok_or(Error::Length)?;
            }
        }
        let bytes = end * kind.bytes();
        self.buffer.subspan(0, bytes).map_err(|_| Error::Address)
    }
}

/// A single distribution round. The last box on each axis can be short.
/// Unused TPCs participate in the firmware completion protocol.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IndexSpace {
    pub base: [u32; 5],
    pub grid: [u32; 5],
    pub box_size: [u32; 5],
    pub first_tpc: u32,
}

impl IndexSpace {
    fn context(self) -> Result<[u32; 22], Error> {
        if self.first_tpc >= TPCS {
            return Err(Error::Job);
        }
        let mut count = 1u32;
        for i in 0..5 {
            let (grid, width) = (self.grid[i], self.box_size[i]);
            if width == 0 || width > grid {
                return Err(Error::Length);
            }
            // The untrimmed final box must also fit signed coordinate
            // arithmetic, even when only a short tail is dispatched.
            let boxes = grid.div_ceil(width);
            if u64::from(self.base[i]) + u64::from(boxes) * u64::from(width) > i32::MAX as u64 {
                return Err(Error::Length);
            }
            count = count
                .checked_mul(boxes)
                .filter(|&n| n <= TPCS)
                .ok_or(Error::Length)?;
        }
        let mut wd = [0; 22];
        wd[..5].copy_from_slice(&self.base);
        wd[5..10].copy_from_slice(&self.grid);
        wd[10..15].copy_from_slice(&self.box_size);
        wd[15] = (1 << 8) | self.first_tpc;
        wd[16] = 32 << 16;
        Ok(wd)
    }
}

/// Check kernel-specific access patterns against the bound arguments.
pub type ValidateArgs = fn(&[Tensor], &[u32], &IndexSpace) -> Result<(), Error>;

/// Trusted metadata distributed separately from the untrusted kernel file.
/// The validator must check the kernel-specific relationship between the
/// index space, tensor shapes and scalar values (including vector tails).
/// Review all branch targets, loop exits and termination for the pinned
/// text. Execution must stay inside that text on every valid input.
/// Authentication cannot prove what arbitrary machine code will access.
#[derive(Clone, Copy)]
pub struct KernelSpec<'a> {
    pub text_sha384: [u8; 48],
    pub operands: &'a [Operand],
    pub scalar_words: usize,
    pub validate: ValidateArgs,
}

/// Trusted contract for a single partial U32 output. The reviewed code must
/// write exactly `words` consecutive elements starting at the coordinate in
/// `offset_scalar` and leave all other elements untouched. Both indices are
/// zero based. Use only with a separately reviewed instruction digest.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct U32Slice {
    pub output: usize,
    pub offset_scalar: usize,
    pub words: u32,
}

impl U32Slice {
    /// Build the aligned descriptor and word coordinate for an exact write.
    /// The parent must contain the entire descriptor, including its prefix.
    pub fn descriptor(self, parent: Span, destination: Span) -> Result<(Tensor, u32), Error> {
        if !(1..=64).contains(&self.words) || destination.bytes() != u64::from(self.words) * 4 {
            return Err(Error::Length);
        }
        if !destination.address().is_multiple_of(4) {
            return Err(Error::Alignment);
        }
        let prefix = destination.address() % CACHE_LINE;
        let base = destination.address() - prefix;
        let offset = (prefix / 4) as u32;
        let start = base.checked_sub(parent.address()).ok_or(Error::Address)?;
        let span = parent
            .subspan(start, prefix + destination.bytes())
            .map_err(|_| Error::Address)?;
        Arena::hbm(span.address(), span.bytes()).map_err(|_| Error::Address)?;
        Ok((Tensor::dense(span, &[offset + self.words])?, offset))
    }

    fn written(
        self,
        tensor: Tensor,
        full: Span,
        scalars: &[u32],
        space: &IndexSpace,
    ) -> Result<Span, Error> {
        let offset = scalars[self.offset_scalar];
        if offset >= 32
            || space.base != [0; 5]
            || space.grid != [1; 5]
            || space.box_size != [1; 5]
            || tensor != Tensor::dense(tensor.buffer, &[offset + self.words])?
        {
            return Err(Error::Job);
        }
        Arena::hbm(full.address(), full.bytes()).map_err(|_| Error::Address)?;
        full.subspan(u64::from(offset) * 4, u64::from(self.words) * 4)
            .map_err(|_| Error::Address)
    }
}

/// An immutable reviewed instruction stream and its argument contract.
pub struct Authenticated<'a> {
    kernel: Kernel<'a>,
    entry: Option<u32>,
    fetch: Fetch,
    spec: KernelSpec<'a>,
    slice: Option<U32Slice>,
    needs_h6: bool,
    small_vlm: bool,
    prefetch_on_growth: bool,
}

impl<'a> KernelSpec<'a> {
    /// Authenticate a single-point kernel with one exact partial U32 store
    /// interval. Supply an aligned HBM tensor of shape [offset + words] at
    /// the selected output slot. Offset is a word coordinate in 0..32.
    /// The ordinary validator sees the original descriptor and scalars.
    /// The DAG sees only the written interval for dependencies and aliases.
    /// As with the rest of KernelSpec, the footprint is a trusted assertion
    /// about the pinned code. The digest alone cannot prove that assertion.
    pub fn authenticate_u32_slice(
        self,
        kernel: Kernel<'a>,
        slice: U32Slice,
    ) -> Result<Authenticated<'a>, Error> {
        if self.operands.get(slice.output) != Some(&Operand::Output(Element::U32))
            || slice.offset_scalar >= self.scalar_words
            || !(1..=64).contains(&slice.words)
        {
            return Err(Error::Job);
        }
        let mut auth = self.authenticate(kernel)?;
        auth.slice = Some(slice);
        Ok(auth)
    }

    /// Only raw instruction bytes are pinned, including for an ELF input.
    ///
    /// Refuses a text that loses a scalar register write with
    /// [`Error::StaleAddress`], which names the byte offsets of the first
    /// such pair. See the crate README.
    pub fn authenticate(self, kernel: Kernel<'a>) -> Result<Authenticated<'a>, Error> {
        let auth = self.admit(kernel)?;
        hazard::none(auth.kernel.text())?;
        Ok(auth)
    }

    /// Admit a text that loses scalar register writes on purpose, to measure
    /// what the engine does. Not for work: the kernel uses old addresses.
    /// `expected` must name exactly the pairs in the text, and at least one.
    pub fn authenticate_stale_address_probe(
        self,
        kernel: Kernel<'a>,
        expected: &[StaleAddress],
    ) -> Result<Authenticated<'a>, Error> {
        if expected.is_empty() || kernel.stale_addresses()? != expected {
            return Err(Error::Job);
        }
        self.admit(kernel)
    }

    fn admit(self, kernel: Kernel<'a>) -> Result<Authenticated<'a>, Error> {
        if !(1..=MAX_TENSORS).contains(&self.operands.len())
            || self.scalar_words > MAX_SCALARS
            || !kernel.text().len().is_multiple_of(32)
        {
            return Err(Error::Length);
        }
        if sha384(kernel.text()) != self.text_sha384
            || super::native::excluded(kernel.text(), &self.text_sha384)
        {
            return Err(Error::Job);
        }
        let needs_h6 = super::scan::needs_h6(kernel.text())?;
        let fetch = if kernel.text().len() <= KERNEL_BYTES as usize / 2 {
            Fetch::Half
        } else {
            Fetch::Full
        };
        Ok(Authenticated {
            kernel,
            fetch,
            spec: self,
            entry: None,
            slice: None,
            needs_h6,
            small_vlm: needs_h6,
            prefetch_on_growth: false,
        })
    }
}

/// Which program to materialize for a checked launch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cache {
    /// Include instruction prefetch and the CP fence before first use.
    /// Within one list an earlier launch can supply the same window
    /// when its active workers cover every worker in this launch.
    /// Text up to 32 KiB fetches the lower half of the 64 KiB window.
    /// See [`Authenticated::with_full_prefetch`] for the full-window control.
    Prefetch,
    /// Only after a successful prefetch launch with identical, immutable
    /// code and entry on every active worker, at the same address and with no intervening
    /// eviction. Prefetch again when growing the box count or changing the
    /// starting worker of a partial round. DAGs enforce both conditions.
    Resident,
}

/// Fully validated TPC work. The stock ARC supplies TID ranges and the
/// completion address using its allocated SO set. No raw SOB is accepted.
#[derive(Clone)]
pub struct Launch {
    pub(crate) code: Span,
    pub(crate) entry: Option<u32>,
    pub(crate) digest: [u8; 48],
    pub(crate) needs_h6: bool,
    pub(crate) small_vlm: bool,
    pub(crate) cache: Cache,
    fetch: Fetch,
    pub(crate) views: Vec<View>,
    scalars: Vec<u32>,
    program: Vec<u32>,
    prefetch_words: usize,
    prefetch_on_growth: bool,
    context: [u32; 22],
}

#[derive(Clone)]
pub(crate) struct View {
    pub(crate) span: Span,
    pub(crate) operand: Operand,
    // The descriptor includes the aligned prefix of a U32 slice. Keep
    // this separate from the exact logical access used by the graph.
    pub(crate) descriptor: Tensor,
    pub(crate) tensor: Tensor,
}

impl View {
    /// With equal byte ranges, dense views may reshape. A pitched edge
    /// must preserve the row boundaries, including every unaccessed gap.
    pub(crate) fn matches_matrix(&self, kind: Element, rows: u32, cols: u32, pitch: u32) -> bool {
        if self.operand.element() != kind {
            return false;
        }
        if rows == 1 || pitch == cols {
            // Footprint validation bounds the product and rules out
            // overlapping elements. Equality excludes any internal gaps.
            let elements: u64 = self.tensor.size.map(u64::from).into_iter().product();
            elements == u64::from(rows) * u64::from(cols)
        } else {
            self.tensor.size == [cols, rows, 1, 1, 1] && self.tensor.stride[1] == pitch
        }
    }
}

impl Launch {
    // IndexSpace::context validated these dimensions and bounded the
    // product to TPCS. A short last box still uses a worker.
    fn active_boxes(&self) -> u32 {
        let wd = self.context();
        (0..5).map(|i| wd[5 + i].div_ceil(wd[10 + i])).product()
    }

    // Only previously active workers can reuse a resident kernel. Preserve
    // the stricter ban on all partial-round rotations, even when a smaller
    // shifted assignment could fit inside the old one.
    pub(crate) fn requires_fresh_list(&self, previous: &Self) -> bool {
        let current = self.active_boxes();
        let prior = previous.active_boxes();
        // A changed entry on growth writes the whole register bank and
        // fetches code unless this list already covered every worker.
        // Never use a tensor delta for newly active workers.
        let fresh_kernel = self.cache == Cache::Prefetch
            && (self.digest != previous.digest || self.entry != previous.entry);
        (current > prior && !fresh_kernel)
            || (self.context[15] & 0xff != previous.context[15] & 0xff
                && (current < TPCS || prior < TPCS))
    }

    // Only within a single ordered train. All ranks received the complete
    // first descriptor. No other list can change their CFG_QM registers.
    #[cfg(test)]
    pub(crate) fn program_after(&self, previous: &Self) -> Result<Vec<u32>, Error> {
        self.program_after_covered(previous, previous.active_boxes())
    }

    fn program_after_covered(&self, previous: &Self, covered: u32) -> Result<Vec<u32>, Error> {
        if self.requires_fresh_list(previous)
            || !(previous.active_boxes()..=TPCS).contains(&covered)
        {
            return Err(Error::Job);
        }
        let same_window = self.code == previous.code && self.digest == previous.digest;
        if !same_window || self.entry != previous.entry {
            if self.cache != Cache::Prefetch {
                return Err(Error::Job);
            }
            // A new entry always reloads the kernel base, the full tensor
            // setup and all scalars. Only omit the shared prefetch and its
            // fence when every current worker has seen this window.
            if same_window
                && self.entry.is_some()
                && previous.entry.is_some()
                && self.active_boxes() <= covered
            {
                return Ok(self
                    .program
                    .get(self.prefetch_words..)
                    .ok_or(Error::Length)?
                    .to_vec());
            }
            return Ok(self.program.clone());
        }
        if self.context[5..15] != previous.context[5..15]
            || self.small_vlm != previous.small_vlm
            || self.scalars.len() != previous.scalars.len()
            || self.views.len() != previous.views.len()
            || self.views.iter().zip(&previous.views).any(|(a, b)| {
                a.operand != b.operand
                    || a.descriptor.size != b.descriptor.size
                    || a.descriptor.stride != b.descriptor.stride
            })
        {
            return Ok(self.program.clone());
        }
        let mut out = Vec::new();
        for (i, (a, b)) in self.views.iter().zip(&previous.views).enumerate() {
            let addr = a.descriptor.buffer.address();
            if addr != b.descriptor.buffer.address() {
                // Always write both halves, upper then lower, even if a
                // single half changed. Never patch indirect address slots.
                super::absolute(&mut out, super::tensor_base(i), addr);
            }
        }
        for (i, (&a, &b)) in self.scalars.iter().zip(&previous.scalars).enumerate() {
            if a != b {
                super::scalar(&mut out, i, a);
            }
        }
        // Even an identical launch needs its own return to the ARC queue.
        super::return_to_arc(&mut out);
        Ok(out)
    }

    pub fn program(&self) -> &[u32] {
        &self.program
    }

    pub(crate) fn program_with_bases(
        &self,
        bases: Option<&crate::packets::dag::DynamicBaseLayout>,
    ) -> Result<(Vec<u32>, bool), Error> {
        let Some(layout) = bases else {
            return Ok((self.program.clone(), false));
        };
        if layout.overlaps_any(self.code) {
            return Err(Error::Address);
        }
        let tensors: Vec<Tensor> = self.views.iter().map(|v| v.descriptor).collect();
        let operands: Vec<Operand> = self.views.iter().map(|v| v.operand).collect();
        let (words, _, used) = super::encode_with_bases(
            self.code.address(),
            self.entry.unwrap_or(0),
            &tensors,
            &operands,
            &self.scalars,
            (self.cache == Cache::Prefetch).then_some(self.fetch),
            self.small_vlm,
            Some(layout),
        )?;
        Ok((words, used))
    }

    pub(crate) fn program_after_covered_with_bases(
        &self,
        previous: &Self,
        covered: u32,
        bases: Option<&crate::packets::dag::DynamicBaseLayout>,
    ) -> Result<(Vec<u32>, bool), Error> {
        let Some(layout) = bases else {
            return Ok((self.program_after_covered(previous, covered)?, false));
        };
        if layout.overlaps_any(self.code) {
            return Err(Error::Address);
        }
        if self.requires_fresh_list(previous)
            || !(previous.active_boxes()..=TPCS).contains(&covered)
        {
            return Err(Error::Job);
        }
        let tensors: Vec<Tensor> = self.views.iter().map(|v| v.descriptor).collect();
        let operands: Vec<Operand> = self.views.iter().map(|v| v.operand).collect();
        let same_window = self.code == previous.code && self.digest == previous.digest;
        if !same_window || self.entry != previous.entry {
            if self.cache != Cache::Prefetch {
                return Err(Error::Job);
            }
            let (words, prefetch_words, used) = super::encode_with_bases(
                self.code.address(),
                self.entry.unwrap_or(0),
                &tensors,
                &operands,
                &self.scalars,
                Some(self.fetch),
                self.small_vlm,
                Some(layout),
            )?;
            if same_window
                && self.entry.is_some()
                && previous.entry.is_some()
                && self.active_boxes() <= covered
            {
                return Ok((
                    words.get(prefetch_words..).ok_or(Error::Length)?.to_vec(),
                    used,
                ));
            }
            return Ok((words, used));
        }
        if self.context[5..15] != previous.context[5..15]
            || self.small_vlm != previous.small_vlm
            || self.scalars.len() != previous.scalars.len()
            || self.views.len() != previous.views.len()
            || self.views.iter().zip(&previous.views).any(|(a, b)| {
                a.operand != b.operand
                    || a.descriptor.size != b.descriptor.size
                    || a.descriptor.stride != b.descriptor.stride
            })
        {
            let (words, _, used) = super::encode_with_bases(
                self.code.address(),
                self.entry.unwrap_or(0),
                &tensors,
                &operands,
                &self.scalars,
                (self.cache == Cache::Prefetch).then_some(self.fetch),
                self.small_vlm,
                Some(layout),
            )?;
            return Ok((words, used));
        }
        let mut out = Vec::new();
        let mut used_dynamic = false;
        for (i, (a, b)) in self.views.iter().zip(&previous.views).enumerate() {
            let dyn_a = layout.resolve_span(a.descriptor.buffer)?;
            if dyn_a.is_some() {
                used_dynamic = true;
            }
            let addr = a.descriptor.buffer.address();
            if addr != b.descriptor.buffer.address() {
                let reg = super::tensor_base(i);
                if let Some(dyn_ref) = dyn_a {
                    let pkt = g2cf_proto::qman::encode_wreg64_auto(
                        reg as u16,
                        dyn_ref.slot,
                        dyn_ref.offset,
                        false,
                        false,
                        true,
                    )
                    .map_err(|_| Error::Address)?;
                    out.extend_from_slice(pkt.as_slice());
                } else {
                    super::absolute(&mut out, reg, addr);
                }
            }
        }
        for (i, (&a, &b)) in self.scalars.iter().zip(&previous.scalars).enumerate() {
            if a != b {
                super::scalar(&mut out, i, a);
            }
        }
        super::return_to_arc(&mut out);
        Ok((out, used_dynamic))
    }
    pub(crate) fn scalars(&self) -> &[u32] {
        &self.scalars
    }

    pub fn context(&self) -> &[u32; 22] {
        &self.context
    }
    pub fn needs_h6(&self) -> bool {
        self.needs_h6
    }
    /// True when `KERNEL_CONFIG.small_vlm` (bit 0 at `0xbb14`) is set so
    /// special-function LUT cache fills do not alias static vector local memory.
    pub fn small_vlm(&self) -> bool {
        self.small_vlm
    }
    /// True when this launch cannot follow `previous` in one TPC list, so a
    /// pipelined graph starts a new work batch before it.
    pub fn starts_list_after(&self, previous: &Self) -> bool {
        self.requires_fresh_list(previous)
    }
}

impl Authenticated<'_> {
    /// Request 64 KiB whenever this kernel emits a prefetch. An in-list
    /// update in the same immutable window can reuse a previous fetch. Apply this
    /// setting to the first use too if the upper half must be initialized.
    /// The default short fetch leaves the upper half of the instruction
    /// cache unspecified. Both policies require the same immutable, aligned,
    /// zero-padded 64 KiB allocation and the same reviewed kernel text.
    /// Resident launches never issue an instruction prefetch.
    #[must_use]
    pub fn with_full_prefetch(mut self) -> Self {
        self.fetch = Fetch::Full;
        self
    }

    pub(crate) fn digest(&self) -> [u8; 48] {
        self.spec.text_sha384
    }

    /// Upload this entire zero-padded window once, then verify readback.
    pub fn image(&self) -> Vec<u8> {
        self.kernel.image()
    }

    /// Bind a kernel to live allocation ranges from a single context.
    /// Keep those allocations and the command buffers mapped and immutable
    /// (except outputs) until the enclosing compute barrier drains.
    pub fn launch(
        &self,
        owned: &[Span],
        code: Span,
        tensors: &[Tensor],
        scalars: &[u32],
        space: IndexSpace,
        cache: Cache,
    ) -> Result<Launch, Error> {
        if self.needs_h6 {
            return Err(Error::Sync);
        }
        self.bind(owned, code, tensors, scalars, space, cache)
    }

    /// True if any entry in this instruction window requires verified H6 state.
    pub fn needs_h6(&self) -> bool {
        self.needs_h6
    }

    /// True when launches of this kernel set `KERNEL_CONFIG.small_vlm` (bit 0).
    pub fn small_vlm(&self) -> bool {
        self.small_vlm
    }

    // Only called after the standalone check above or by the owning runtime.
    pub(crate) fn bind(
        &self,
        owned: &[Span],
        code: Span,
        tensors: &[Tensor],
        scalars: &[u32],
        space: IndexSpace,
        cache: Cache,
    ) -> Result<Launch, Error> {
        if tensors.len() != self.spec.operands.len() || scalars.len() != self.spec.scalar_words {
            return Err(Error::Length);
        }
        let context = space.context()?;
        if !code.address().is_multiple_of(KERNEL_BYTES) {
            return Err(Error::Alignment);
        }
        if code.bytes() != KERNEL_BYTES
            || !Span::disjoint(owned)
            || !owned.iter().any(|s| s.contains(code))
        {
            return Err(Error::Address);
        }
        Arena::hbm(code.address(), KERNEL_BYTES).map_err(|_| Error::Address)?;
        let mut views: Vec<View> = Vec::with_capacity(tensors.len());
        for (i, (&tensor, &operand)) in tensors.iter().zip(self.spec.operands).enumerate() {
            let full = tensor.footprint(operand.element())?;
            let (span, access) = match self.slice {
                Some(slice) if slice.output == i => {
                    let written = slice.written(tensor, full, scalars, &space)?;
                    (written, Tensor::dense(written, &[slice.words])?)
                }
                _ => (full, tensor),
            };
            if !owned.iter().any(|s| s.contains(tensor.buffer))
                || full.overlaps(code)
                || views.iter().any(|other| {
                    (other.operand.writes() || operand.writes()) && span.overlaps(other.span)
                })
            {
                return Err(Error::Address);
            }
            views.push(View {
                span,
                operand,
                descriptor: tensor,
                tensor: access,
            });
        }
        (self.spec.validate)(tensors, scalars, &space)?;
        let small_vlm = self.small_vlm;
        let (program, prefetch_words) = encode(
            code.address(),
            self.entry.unwrap_or(0),
            tensors,
            self.spec.operands,
            scalars,
            (cache == Cache::Prefetch).then_some(self.fetch),
            small_vlm,
        );
        Ok(Launch {
            code,
            digest: self.digest(),
            entry: self.entry,
            needs_h6: self.needs_h6,
            small_vlm,
            cache,
            fetch: self.fetch,
            views,
            scalars: scalars.to_vec(),
            program,
            prefetch_words,
            prefetch_on_growth: self.prefetch_on_growth,
            context,
        })
    }
}
