// SPDX-License-Identifier: MIT OR Apache-2.0
//! Bounded resident MME / typed TPC graphs on the exclusive Stage 5 scheduler.
//!
//! [Layout::compile] and [Program::commands] are offline. [with_owner] is
//! the opt-in live path. It verifies the combined image set, SCAL pools,
//! card lease and all workers before exposing a data arena. A wave runs
//! one single-tile product and one whole-rank typed launch. Exact data
//! aliases determine their order. Every wave drains before the next.
//!
//! This offline example reuses one product twice. Each TPC launch reads
//! the freshly produced matrix as 24 dense vectors, adds its own scalar
//! and writes a different destination. In a live session use the layout
//! returned by [Owner::layout] and install the initialized data image.
//!
//! ```
//! use g2cf_exec::{
//!     arena::Arena,
//!     runtime::scheduler_graph::{Edge, Feedback, Layout, Request},
//!     tpc::{Refresh, Scalars, Tensor, TypedBinding, native::{Plan, Pointwise}},
//! };
//! use g2cf_mme_desc::{Gemm, Input};
//!
//! let shared = Arena::hbm(0x1001_6000_5000_0000, 4 << 20)?.backing();
//! let layout = Layout::new(shared)?;
//! let d = layout.data();
//! let a = d.subspan(0, 6144)?;
//! let c = d.subspan(8192, 6144)?;
//! let y = d.subspan(16384, 2 * 6144)?;
//! let b = d.subspan(32768, 2 << 20)?;
//! let product = Gemm::contiguous(3, 1024, 1024, Input::Bf16,
//!     a.address(), b.address(), c.address())?;
//! let program = layout.compile(Request {
//!     inputs: &[a, b], outputs: &[c, y], products: &[product], order: &[0, 0],
//!     kernel: Plan { kernel: Pointwise::Bf16Add, unroll: 1 }, rows_per_rank: 1,
//!     bindings: &[
//!         TypedBinding { tensor: Tensor::dense(c, &[128, 24])?, step: 0 },
//!         TypedBinding { tensor: Tensor::dense(y, &[128, 24])?, step: 6144 },
//!     ],
//!     scalars: Scalars::PerDispatch { width: 1, words: &[0x3f80, 0x4000] },
//!     refresh: Refresh::Full,
//!     feedback: Feedback { first: c.subspan(0, 128)?, advance: 0, payload: 0, stop: None },
//! })?;
//! assert_eq!(program.waves().len(), 2);
//! assert!(program.waves().iter().all(|w| w.mme == 0 && w.edge == Edge::MmeToTpc));
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
use super::*;
use crate::{
    kernel::Kernel,
    tpc::{self, Element, Launch, Refresh, Scalars, TypedBinding, TypedPlan, native},
};
use g2cf_proto::edma::{Descriptor, H2H, Ring};
pub use wire::{CiPolicy, Edge, Wave};

mod compile;
mod owner;
mod trial;
pub use owner::{Owner, Report, with_owner};
pub use trial::{Trial, preflight, qualify};

/// A private address plan for one region-5 allocation. No device access.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    shared: Span,
    pages: Span,
    patch: Span,
    trigger: Span,
    ring: Span,
    flag: Span,
    code: Span,
    data: Span,
}

/// One HBM copy gated by each physical MME completion. The source of
/// each transfer must be initialized input or part of that wave's dense
/// MME result. A zero advance rereads the same location after each drain.
#[derive(Clone, Copy, Debug)]
pub struct Feedback {
    /// The first transfer, including its exact byte count (a multiple of 128).
    pub first: Span,
    pub advance: u32,
    /// Four-byte offsets inside the transfer. None leaves the separate
    /// stop word clear. A nonzero stop takes precedence over EOS.
    pub payload: u32,
    pub stop: Option<u32>,
}

/// One immutable graph. All storage is relative to the owning [Layout]
/// through absolute, bounds-checked spans. Every input must be initialized.
/// Write storage starts undefined. Reads require a matching producer.
#[derive(Clone, Copy, Debug)]
pub struct Request<'a> {
    pub inputs: &'a [Span],
    pub outputs: &'a [Span],
    /// 1–64 resident products. Each must fit one two-engine activation.
    pub products: &'a [Gemm],
    /// 1–64 page indices. Repeated indices reuse the same physical page.
    pub order: &'a [u8],
    /// One reviewed native pointwise image per graph.
    pub kernel: native::Plan,
    pub rows_per_rank: u32,
    pub bindings: &'a [TypedBinding],
    pub scalars: Scalars<'a>,
    pub refresh: Refresh,
    pub feedback: Feedback,
}

/// Immutable host-side result of lowering and checking every wave.
/// Repeated runs restamp the two worker descriptors after a full drain.
pub struct Program {
    layout: Layout,
    waves: Vec<Wave>,
    pages: Vec<u8>,
    code: Vec<u8>,
    patch: [u32; tpc_indirect::TYPED_WORDS],
    feedback: Feedback,
    rows: u32,
    data: Span,
}

/// Select V3 only for a representable schedule with identical engine work.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Encoding {
    Mixed,
    Graph,
}

/// Options for a fresh invocation. Use quota one to pace it from the host.
#[derive(Clone, Copy, Debug)]
pub struct Options {
    pub encoding: Encoding,
    pub policy: CiPolicy,
    pub quota: u32,
    pub head: u32,
    pub eos: u32,
}

impl Layout {
    /// Reserve disjoint storage for every possible command and the entire
    /// padded instruction window, then expose only the remaining data span.
    pub fn new(shared: Span) -> Result<Self> {
        let base = shared.address() as u32;
        if base & 0xf000_0fff != 0x5000_0000
            || !shared.bytes().is_multiple_of(PAGE)
            || shared.bytes() > u64::from(0x6000_0000 - base)
        {
            return Err("graph requires one page-aligned region-5 allocation".into());
        }
        let mut a = Arena::hbm(shared.address(), shared.bytes())?;
        Ok(Self {
            shared,
            flag: a.persistent(PAGE, PAGE)?,
            ring: a.persistent(PAGE, PAGE)?,
            patch: a.persistent(PAGE, PAGE)?,
            trigger: a.persistent(PAGE, PAGE)?,
            pages: a.persistent(PAGE * u64::from(abi::SLOTS), PAGE)?,
            code: a.persistent(tpc::KERNEL_BYTES, tpc::KERNEL_BYTES)?,
            data: a.persistent(a.remaining(), PAGE)?,
        })
    }

    pub fn data(self) -> Span {
        self.data
    }
}

impl Program {
    pub fn waves(&self) -> &[Wave] {
        &self.waves
    }

    /// Page-aligned prefix containing all declared operands and guards.
    /// Install exactly these bytes before executing the graph.
    pub fn data(&self) -> Span {
        self.data
    }

    fn ring(&self, generation: u32) -> Result<Vec<u8>> {
        let f = self.feedback;
        let shared = self.layout.shared;
        let ring = Ring {
            initial: 0,
            repeat: self.waves.len() as u32,
            gate: Some(ID + 2),
            hbm: Window {
                base: shared.address(),
                bytes: shared.bytes().try_into()?,
                alignment: 128,
            },
            sram: Window::default(),
            host: Window::default(),
            entries: &[Descriptor {
                src: f.first.address(),
                dst: self.layout.flag.address(),
                bytes: f.first.bytes().try_into()?,
                flags: H2H,
                sob: ID + 3,
                delta: 1,
            }],
        };
        let words = if f.advance == 0 {
            ring.encode(generation)
        } else {
            ring.encode_stream(generation, f.advance)
        }
        .map_err(|e| e.to_string())?;
        let mut image = bytes(&words);
        image.resize(PAGE as usize, 0);
        Ok(image)
    }

    /// Construct all publications before starting the child. A terminal
    /// stop or EOS discards any remaining prebuilt continuations.
    pub fn commands(&self, first: u32, options: Options) -> Result<Vec<[u32; 64]>> {
        let limit = self.waves.len() as u32;
        if !(1..=limit).contains(&options.quota) {
            return Err("invalid graph quota".into());
        }
        let l = self.layout;
        let pages = (self.pages.len() as u64 / PAGE) as u32;
        let plan = wire::Mixed {
            step: wire::Step {
                limit,
                head: options.head,
                gate: ID + 2,
                completion: ID + 3,
                initial: 0,
                delta: 1,
                stop: self.feedback.stop.unwrap_or(PAGE as u32 - 4),
                payload: self.feedback.payload,
                stride: 0,
                eos: options.eos,
            },
            mme_page: l.pages.address(),
            mme_stride: if pages == 1 { 0 } else { PAGE as u32 },
            tpc_ecb: l.trigger.address() as u32,
            mme_sob: ID,
            tpc_sob: ID + 1,
            receipt: ID + 4,
            monitor: sync::MON,
            shared_base: l.shared.address(),
            shared_bytes: l.shared.bytes().try_into()?,
            sob_first: ID,
            sob_count: 8,
            mon_first: sync::MON,
            mon_count: 24,
            quota: options.quota,
            ci_policy: options.policy,
        };
        if options.encoding == Encoding::Mixed
            && self.waves.iter().enumerate().any(|(i, wave)| {
                wave.edge != Edge::Parallel
                    || usize::from(wave.mme) != if pages == 1 { 0 } else { i }
            })
        {
            return Err("V3 cannot express this schedule".into());
        }
        let flag = l.flag.address() as u32;
        let graph = wire::Graph {
            plan,
            pages,
            waves: &self.waves,
        };
        let mut commands = Vec::new();
        for cursor in (0..limit).step_by(options.quota as usize) {
            let seq = first
                .checked_add(commands.len() as u32)
                .ok_or("graph sequence wrap")?;
            let cmd = match options.encoding {
                Encoding::Graph => graph.encode(seq, flag, cursor),
                Encoding::Mixed => plan.encode(seq, flag, cursor),
            };
            commands.push(cmd.map_err(|e| e.to_string())?);
        }
        Ok(commands)
    }
}
