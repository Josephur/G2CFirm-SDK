// SPDX-License-Identifier: MIT OR Apache-2.0
//! Host-side authentication for the opt-in mode 4 TPC image.
use super::*;
use g2cf_proto::{
    tpc_indirect::{Access, Refresh, Scalars, TYPED_WORDS, TypedList, TypedTensor},
    window::Window,
};

/// One checked slot. The buffer must contain the entire series, including
/// every row gap and byte advance through the last accessed element.
#[derive(Clone, Copy, Debug)]
pub struct TypedBinding {
    pub tensor: Tensor,
    /// Byte advance between dispatches, or zero to reuse the same storage.
    pub step: u32,
}

/// Build an immutable mode 4 page offline. The owning context must check
/// the firmware capability, bind its own ECB and completion resources,
/// verify the entire code window and retain all allocations through drain.
/// No work is submitted by this encoder.
#[derive(Clone, Copy, Debug)]
pub struct TypedPlan<'a> {
    /// Per-rank box. The full grid multiplies the split dimension by 24.
    pub grid: [u32; 5],
    pub split: u32,
    /// ARC address of the fixed trigger in shared HBM.
    pub ecb: u32,
    /// Stock compute1 or an exclusive scheduler's private global short SOB.
    pub completion: Option<u32>,
    /// Disjoint data and instruction allocations from one context.
    pub hbm: Option<Span>,
    pub sram: Option<Span>,
    pub code: Span,
    /// Slots in the authenticated kernel's operand order.
    pub bindings: &'a [TypedBinding],
    pub repeat: u32,
    pub scalars: Scalars<'a>,
    pub refresh: Refresh,
}

fn window(span: Span) -> Result<Window, Error> {
    Ok(Window {
        base: span.address(),
        bytes: span.bytes().try_into().map_err(|_| Error::Length)?,
        alignment: CACHE_LINE as u32,
    })
}

impl TypedPlan<'_> {
    /// Apply the kernel-specific validator to *every* dispatch, including
    /// unchanged scalar rows. Partial-store contracts and H6 kernels need
    /// execution state that this firmware does not provide.
    pub fn encode(
        self,
        kernel: &Authenticated<'_>,
        generation: u32,
    ) -> Result<[u32; TYPED_WORDS], Error> {
        self.encode_with(kernel, generation, |_| {})
    }

    // A graph must check the same per-dispatch views that were authenticated
    // for the worker, including the final scalar row and byte advances.
    pub(crate) fn encode_with(
        self,
        kernel: &Authenticated<'_>,
        generation: u32,
        mut visit: impl FnMut(Launch),
    ) -> Result<[u32; TYPED_WORDS], Error> {
        if kernel.slice.is_some() || kernel.needs_h6() || kernel.small_vlm() {
            return Err(Error::Job);
        }
        if self.bindings.len() != kernel.spec.operands.len() {
            return Err(Error::Length);
        }
        let data: Vec<_> = self.hbm.into_iter().chain(self.sram).collect();
        let mut owned = data.clone();
        owned.push(self.code);
        if !Span::disjoint(&owned)
            || self
                .bindings
                .iter()
                .any(|b| !data.iter().any(|s| s.contains(b.tensor.buffer)))
        {
            return Err(Error::Address);
        }
        let mut tensors = Vec::with_capacity(self.bindings.len());
        let mut views = Vec::with_capacity(self.bindings.len());
        for (i, (b, &op)) in self.bindings.iter().zip(kernel.spec.operands).enumerate() {
            let t = b.tensor;
            tensors.push(TypedTensor {
                base: t.buffer.address(),
                slot: i as u32,
                element: op.element(),
                size: t.size,
                stride: t.stride,
                step: b.step,
                access: if op.writes() {
                    Access::Write
                } else {
                    Access::Read
                },
            });
            views.push(Tensor {
                buffer: t.footprint(op.element())?,
                ..t
            });
        }
        // Prove counts, complete byte extents, aliases, split and scalar
        // table bounds before using any of them as indices.
        let page = TypedList {
            grid: self.grid,
            split: self.split,
            ecb: self.ecb,
            completion: self.completion,
            hbm: self.hbm.map(window).transpose()?.unwrap_or_default(),
            sram: self.sram.map(window).transpose()?.unwrap_or_default(),
            code: window(self.code)?,
            tensors: &tensors,
            repeat: self.repeat,
            scalars: self.scalars,
            refresh: self.refresh,
        }
        .encode(generation)
        .map_err(|_| Error::Job)?;
        let mut grid = self.grid;
        grid[self.split as usize] *= TPCS;
        let space = IndexSpace {
            base: [0; 5],
            grid,
            box_size: self.grid,
            first_tpc: 0,
        };
        for index in 0..self.repeat {
            for (v, b) in views.iter_mut().zip(self.bindings) {
                v.buffer = b
                    .tensor
                    .buffer
                    .subspan(u64::from(index) * u64::from(b.step), v.buffer.bytes())
                    .map_err(|_| Error::Address)?;
            }
            let args = match self.scalars {
                Scalars::Fixed(words) => words,
                Scalars::PerDispatch { width, words } => {
                    &words[(index * width) as usize..((index + 1) * width) as usize]
                }
            };
            visit(kernel.launch(&owned, self.code, &views, args, space, Cache::Prefetch)?);
        }
        Ok(page)
    }
}
