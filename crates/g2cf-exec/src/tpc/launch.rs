// SPDX-License-Identifier: MIT OR Apache-2.0
//! Checked, single-WD launches for the stock Gaudi 2 compute TPC group.
//! All shapes and strides use elements, fastest dimension first. Only
//! explicitly authenticated 32-bit index kernels can enter this encoder.

use super::{KERNEL_BYTES, TPCS, encode};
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
pub use typed::{TypedBinding, TypedPlan};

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
    spec: KernelSpec<'a>,
    slice: Option<U32Slice>,
    needs_h6: bool,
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
    pub fn authenticate(self, kernel: Kernel<'a>) -> Result<Authenticated<'a>, Error> {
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
        Ok(Authenticated {
            kernel,
            spec: self,
            slice: None,
            needs_h6,
        })
    }
}

/// Which program to materialize for a checked launch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cache {
    /// Include instruction prefetch and the CP fence before first use.
    Prefetch,
    /// Only after a successful prefetch launch with identical, immutable
    /// code at the same address on every active worker, with no intervening
    /// eviction. Prefetch again when growing the box count or changing the
    /// starting worker of a partial round. DAGs enforce both conditions.
    Resident,
}

/// Fully validated TPC work. The stock ARC supplies TID ranges and the
/// completion address using its allocated SO set. No raw SOB is accepted.
#[derive(Clone)]
pub struct Launch {
    pub(crate) code: Span,
    pub(crate) digest: [u8; 48],
    pub(crate) needs_h6: bool,
    pub(crate) small_vlm: bool,
    pub(crate) cache: Cache,
    pub(crate) views: Vec<View>,
    scalars: Vec<u32>,
    program: Vec<u32>,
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
        // A different authenticated kernel necessarily emits its entire
        // prefetch, CP fence and kernel base on every rank (program_after).
        // Preserve that path at a fixed start. Never use a delta on growth.
        let fresh_kernel = self.cache == Cache::Prefetch && self.digest != previous.digest;
        (current > prior && !fresh_kernel)
            || (self.context[15] & 0xff != previous.context[15] & 0xff
                && (current < TPCS || prior < TPCS))
    }

    // Only within a single ordered train. All ranks received the complete
    // first descriptor. No other list can change their CFG_QM registers.
    pub(crate) fn program_after(&self, previous: &Self) -> Result<Vec<u32>, Error> {
        if self.requires_fresh_list(previous) {
            return Err(Error::Job);
        }
        if self.code != previous.code || self.digest != previous.digest {
            if self.cache != Cache::Prefetch {
                return Err(Error::Job);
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
}

impl Authenticated<'_> {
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

    /// Lookup kernels must run through a context with verified H6 state.
    pub fn needs_h6(&self) -> bool {
        self.needs_h6
    }

    /// True when launches of this kernel set `KERNEL_CONFIG.small_vlm` (bit 0).
    pub fn small_vlm(&self) -> bool {
        self.needs_h6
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
        let small_vlm = self.needs_h6;
        let program = encode(
            code.address(),
            tensors,
            self.spec.operands,
            scalars,
            cache,
            small_vlm,
        );
        Ok(Launch {
            code,
            digest: self.digest(),
            needs_h6: self.needs_h6,
            small_vlm,
            cache,
            views,
            scalars: scalars.to_vec(),
            program,
            context,
        })
    }
}
