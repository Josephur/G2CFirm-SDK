// SPDX-License-Identifier: MIT OR Apache-2.0
//! V5 multi-operation autonomous scheduling on the exclusive Stage 5 scheduler.
//!
//! Extends the V4 single-triple wave model with:
//! - Caller-supplied, checked multi-op step programs (`1..=32` ops/step)
//!   mixing stock MME, Compact Mode 3 MME single/multi-WD trains with route
//!   publication fencing (`ROUTER_SYNC_SOB`), Mode 5 multi-kernel/H6/partial-grid
//!   TPC launches, and gated eDMA transfers.
//! - Automatic checked producer/consumer dependency inference and route-fence
//!   verification at compile time (offline, zero device access).
//! - Concurrent generation-protected host ring streaming (`LOOP_STREAM_OFFSET`)
//!   with slot recycling (`limit <= 1024` on a 64-slot ring), backpressure,
//!   asynchronous host stop (`LOOP_HOST_STOP`), HBM stop, EOS, bounds checks,
//!   and fail-closed terminal verification.
pub use super::graph::Feedback;
use super::*;
use crate::packets::dag::CompactTrain;
use crate::tpc::{self, Element, KernelSpec, Refresh, Tensor, TypedBinding, native};
use g2cf_mme_desc::Fp32Gemm;
use g2cf_proto::mme_indirect::G2cfMmeCtrlV1;
pub use stream::{StreamAction, verify_streaming_loopback};

mod compile;
#[cfg(test)]
mod fp32_tests;
mod owner;
mod stream;
mod trial;
pub(in crate::runtime) use owner::with_profile;
pub(in crate::runtime) use trial::{SHARED_BYTES, combined};

pub use owner::{ProgramOwner, with_program_owner, with_sram_program_owner};
pub use trial::{
    ProgramTrial, preflight, preflight_sram, qualify, qualify_dag, qualify_dag_long, qualify_h6,
    qualify_sram_banks, qualify_sram_probe, qualify_tpc_fixtures,
};

/// Bytes reserved for the Compact run table in each [`ProgramLayout`].
pub const COMPACT_TABLE_BYTES: u64 = 8192; // 128 x 64 B runs
/// Number of 4 KiB MME command pages reserved in each [`ProgramLayout`].
pub const MME_POOL_PAGES: u64 = 64; // 256 KiB
/// Total TPC Mode 5 kernel instruction windows reserved (`8 x 64 KiB`).
pub const MAX_TPC_KERNELS: usize = tpc_indirect::PROG_MAX_KERNELS;

/// Private, disjoint region-5 address plan for one V5 autonomous program.
/// Constructed completely offline with zero accelerator access.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProgramLayout {
    pub(super) shared: Span,
    pub(super) flag: Span,
    pub(super) prog_page: Span,
    pub(super) ring: Span,
    pub(super) tpc_patch: Span,
    pub(super) tpc_trigger: Span,
    pub(super) compact_table: Span,
    pub(super) mme_pages: Span,
    pub(super) h6: Option<Span>,
    pub(super) code: [Span; MAX_TPC_KERNELS],
    pub(super) data: Span,
    sram: Option<Span>,
    sram_stage: Option<Span>,
}

impl ProgramLayout {
    /// Reserve disjoint storage for all V5 control pages, Compact run table,
    /// MME ECB/program pool, optional 800 KiB H6 LUT table, and 8 x 64 KiB
    /// TPC kernel windows, then expose the remaining page-aligned data span.
    pub fn new(shared: Span, with_h6: bool) -> Result<Self> {
        Self::allocate(shared, with_h6, None)
    }

    /// Offline plan for `with_sram_program_owner`. The checked MME image
    /// permits SRAM weight banks and pitched Compact runs. Reserve an
    /// isolated HBM transfer window and the full private SRAM aperture.
    pub fn with_sram(shared: Span, with_h6: bool) -> Result<Self> {
        Self::allocate(shared, with_h6, Some(Arena::sram(SRAM_BYTES)?.backing()))
    }

    fn allocate(shared: Span, with_h6: bool, sram: Option<Span>) -> Result<Self> {
        let base = shared.address() as u32;
        if base & 0xf000_0fff != 0x5000_0000
            || !shared.bytes().is_multiple_of(PAGE)
            || shared.bytes() > u64::from(0x6000_0000 - base)
        {
            return Err("V5 program requires one page-aligned region-5 allocation".into());
        }
        let mut a = Arena::hbm(shared.address(), shared.bytes())?;
        let flag = a.persistent(PAGE, PAGE)?;
        let prog_page = a.persistent(PAGE, PAGE)?;
        let ring = a.persistent(PAGE, PAGE)?;
        let tpc_patch = a.persistent(PAGE, PAGE)?;
        let tpc_trigger = a.persistent(PAGE, PAGE)?;
        let compact_table = a.persistent(COMPACT_TABLE_BYTES, PAGE)?;
        let mme_pages = a.persistent(PAGE * MME_POOL_PAGES, PAGE)?;
        let h6 = if with_h6 {
            Some(a.persistent(tpc::H6_BYTES, PAGE)?)
        } else {
            None
        };
        let mut code = [flag; MAX_TPC_KERNELS];
        for slot in &mut code {
            *slot = a.persistent(tpc::KERNEL_BYTES, tpc::KERNEL_BYTES)?;
        }
        let sram_stage = sram.map(|_| a.persistent(256 << 10, PAGE)).transpose()?;
        let data = a.persistent(a.remaining(), PAGE)?;
        Ok(Self {
            shared,
            flag,
            prog_page,
            ring,
            tpc_patch,
            tpc_trigger,
            compact_table,
            mme_pages,
            h6,
            code,
            data,
            sram,
            sram_stage,
        })
    }

    pub fn shared(self) -> Span {
        self.shared
    }

    /// Available only on the explicit V5 SRAM profile.
    pub fn sram(self) -> Option<Span> {
        self.sram
    }

    pub fn flag(self) -> Span {
        self.flag
    }

    pub fn h6(self) -> Option<Span> {
        self.h6
    }

    pub fn data(self) -> Span {
        self.data
    }

    /// Standard private SM2 V5 sync pool (`SOB ID+0..ID+6`, `MON+0..MON+2`).
    pub const fn sync_pool() -> wire::V5SyncPool {
        wire::V5SyncPool {
            sob_first: ID,
            sob_count: 8,
            mon_first: sync::MON,
            mon_count: 24,
            monitor: sync::MON,
            mme_sob: ID,
            tpc_sob: ID + 1,
            edma_gate: ID + 2,
            edma_comp: ID + 3,
            tpc_receipt: ID + 4,
            mme_receipt: ID + 5,
            route_sob: ID + 6,
        }
    }

    /// LBU address of the V5 route publication fence SOB (`ID + 6`) for
    /// `G2cfMmeCtrlV1::sync_sob_lbu_addr` (`CTRL_FLAG_ROUTER_SYNC_SOB`).
    pub const fn route_sob_lbu() -> u32 {
        0xf410_0000 + sync::SM * 0x0020_0000 + ((sync::SOB + 6) << 2)
    }
}

/// One MME stage in a V5 step program.
#[derive(Clone, Debug)]
pub enum MmeStage {
    /// Standard single-tile GEMM. In a mixed Compact table this consumes
    /// one four-byte zero word in the contiguous route array. Cover each
    /// such word with a declared read-only input. The owner checks it on
    /// every launch. Hardware-fenced tables require all entries routed.
    Stock(Gemm),
    /// Single full-K stock tile with BF16 or FP8-143 inputs and direct
    /// FP32 output. The same route-word rules as [Self::Stock] apply.
    /// Panels ([Fp32Gemm::is_panel]) are refused.
    Fp32(Fp32Gemm),
    /// Routed Compact Mode 3 MME train (`1..=64` WDs). When `fenced` is true,
    /// the train waits on `route_sob` via `CTRL_FLAG_ROUTER_SYNC_SOB` published
    /// by an earlier TPC route-writer stage in the same step.
    Compact { train: CompactTrain, fenced: bool },
}

/// Native row programs use the same authenticated instruction and tensor
/// contracts as a host-paced DAG. The storage variant fixes the operand
/// types even when two layouts use byte-identical instructions.
#[derive(Clone, Copy, Debug)]
pub enum NativeRows {
    /// Standard per-channel, packed-byte weight or full-vector dot bindings.
    Quant(native::quant::Plan),
    /// Four-bit weights packed eight per little-endian U32.
    PackedWords(native::quant::Plan),
    /// A dot product clipped to a single FP32 element per row.
    ScalarDot(native::quant::Plan),
    /// Scaled SiLU or gated SiLU with verified H6 tables.
    ScaledSilu(native::quant::activation::Plan),
}

/// One authenticated TPC kernel definition in a Mode 5 program (`0..8`).
#[derive(Clone)]
pub enum TpcKernelDef {
    /// Reviewed native pointwise kernel (`Pointwise::Bf16Add`, etc.).
    Native {
        plan: native::Plan,
        /// Active rank count (`1..=24`).
        active_ranks: u32,
        rows_per_rank: u32,
    },
    /// Reviewed native BF16 kernel including H6 lookup activations.
    Bf16 {
        image: native::bf16::Image,
        grid: [u32; 5],
        box_size: [u32; 5],
    },
    /// Mixed-type kernels have a one-dimensional row grid. The underlying
    /// plan checks channel geometry, scalar clipping and box divisibility.
    Rows {
        image: NativeRows,
        rows: u32,
        box_rows: u32,
    },
    /// Authenticated custom TPC kernel (e.g., `U32_ROUTE`, H6 `BF16_SILU`,
    /// or `U32Slice` partial-store fixture).
    Authenticated {
        spec: &'static KernelSpec<'static>,
        /// Extracted `.text` bytes verified against `spec.text_sha384`.
        text: Vec<u8>,
        base: [u32; 5],
        grid: [u32; 5],
        box_size: [u32; 5],
        /// Reviewed, exact U32 store contract. H6 and small VLM requirements
        /// are derived from the authenticated instruction stream.
        partial_store: Option<tpc::U32Slice>,
    },
}

/// One TPC dispatch stage in a V5 step program.
#[derive(Clone, Debug)]
pub struct TpcStage {
    /// Index into `ProgramRequest::tpc_kernels`.
    pub kernel: usize,
    /// Per-operand bindings (must match kernel operand count/access/types).
    pub bindings: Vec<TypedBinding>,
    /// Per-step scalar arguments (width must match kernel scalar count).
    pub scalars: Vec<u32>,
    /// When `Some(span)`, this TPC stage publishes Compact MME route words to
    /// `span` and arms `MON+2 -> route_sob` (`OP_FLAG_ROUTE_PUB`).
    pub publishes_route: Option<Span>,
}

/// One ordered operation inside a single V5 autonomous step (`1..=32` ops).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepStage {
    /// Index into `ProgramRequest::mme_stages`.
    Mme(usize),
    /// Index into `ProgramRequest::tpc_stages`.
    Tpc(usize),
    /// Trigger one gated eDMA feedback transfer (`edma_gate += 1`).
    Edma,
}

/// Direct HBM feedback source when `StepStage::Edma` is NOT used (`NO_EDMA`),
/// e.g. when a TPC stage writes the step token directly into `layout.flag`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DirectFeedback {
    pub payload_off: u32,
    pub payload_stride: u32,
    pub stop_off: u32,
}

/// Complete offline specification for one V5 autonomous multi-op program.
#[derive(Clone)]
pub struct ProgramRequest<'a> {
    /// Immutable inputs. Initialize every HBM input page via `put_data` before
    /// starting a program. Compact destinations also require initial contents
    /// because a short row or null slot leaves the other values untouched.
    /// Use `put_sram` on every SRAM page, including output guards, before use.
    pub inputs: &'a [Span],
    pub outputs: &'a [Span],
    pub mme_stages: &'a [MmeStage],
    pub tpc_kernels: &'a [TpcKernelDef],
    pub tpc_stages: &'a [TpcStage],
    /// Ordered step body (`1..=32` ops). Producer dependencies & route fences
    /// are inferred and checked automatically from exact operand spans.
    pub step_ops: &'a [StepStage],
    /// Gated eDMA feedback copy (required when `step_ops` contains `StepStage::Edma`).
    pub feedback: Option<Feedback>,
    /// Direct flag-page offsets when `step_ops` has zero `StepStage::Edma` ops.
    /// An explicit payload must be fully written by a dense TPC output. If
    /// neither source is specified the owner supplies a zero-filled page.
    pub direct_feedback: Option<DirectFeedback>,
    /// Step limit (`1..=64` non-stream, `1..=1024` with `stream == true`).
    pub limit: u32,
    pub stream: bool,
    pub refresh: Refresh,
}

/// Runtime options for one execution of a [`CompiledProgram`].
#[derive(Clone, Copy, Debug)]
pub struct ProgramOptions {
    /// Reinstall and check every static page for each execution. Normally
    /// the owner retains immutable pages until a switch or close.
    pub restage: bool,
    /// Read each TPC control via its dedicated host mapping and bring both
    /// immutable command pages back to the host for a diagnostic comparison.
    pub direct_checks: bool,
    /// Keep MME setup separate from flag staging and MME checks separate
    /// from the scheduler's TPC report. Direct host checks are sequential.
    pub serial_checks: bool,
    pub policy: wire::CiPolicy,
    pub quota: u32,
    pub head: u32,
    pub eos: u32,
}

impl Default for ProgramOptions {
    fn default() -> Self {
        Self {
            restage: false,
            direct_checks: false,
            serial_checks: false,
            policy: wire::CiPolicy::Drain,
            quota: 0, // 0 => run full `limit` without quota pauses
            head: 0,
            eos: u32::MAX,
        }
    }
}

// A strong reference held by the owner prevents address reuse from
// turning a different compiled program into an apparent cache hit.
struct Resident {
    pub(super) mme_images: Vec<(Span, Vec<u8>)>,
    pub(super) compact_table_bytes: Vec<u8>,
    pub(super) tpc_code: Vec<(Span, Vec<u8>)>,
    pub(super) tpc_list_words: [u32; tpc_indirect::TYPED_WORDS],
    uses_tpc: bool,
}

/// Immutable compiled V5 autonomous program. Ready for offline inspection or
/// live staging via [`ProgramOwner`].
pub struct CompiledProgram {
    resident: std::sync::Arc<Resident>,
    pub(super) layout: ProgramLayout,
    pub(super) limit: u32,
    pub(super) stream: bool,
    pub(super) has_edma: bool,
    pub(super) needs_h6: bool,
    pub(super) mme_descs: Vec<wire::MmeDesc>,
    pub(super) ops: Vec<wire::StepOp>,
    pub(super) counts: wire::ProgramCounts,
    pub(super) compact_cfg: Option<G2cfMmeCtrlV1>,
    // A stock WD also advances the route cursor inside a mixed table.
    passthrough_slots: Vec<Span>,
    initial_data: Vec<Span>,
    pub(super) compact_wds_per_step: u32,
    pub(super) passthrough_wds_per_step: u32,
    pub(super) tpc_last_boxes: u32,
    pub(super) feedback: Option<Feedback>,
    pub(super) direct_feedback: DirectFeedback,
    pub(super) data_span: Span,
}

impl CompiledProgram {
    pub fn layout(&self) -> ProgramLayout {
        self.layout
    }

    pub fn ops(&self) -> &[wire::StepOp] {
        &self.ops
    }

    pub fn mme_descs(&self) -> &[wire::MmeDesc] {
        &self.mme_descs
    }

    pub fn counts(&self) -> wire::ProgramCounts {
        self.counts
    }

    pub fn limit(&self) -> u32 {
        self.limit
    }

    pub fn is_stream(&self) -> bool {
        self.stream
    }

    pub fn needs_h6(&self) -> bool {
        self.needs_h6
    }

    pub fn has_compact_mme(&self) -> bool {
        self.compact_cfg.is_some()
    }

    pub fn tpc_last_boxes(&self) -> u32 {
        self.tpc_last_boxes
    }

    pub fn data(&self) -> Span {
        self.data_span
    }

    pub fn program_cmd(&self, options: ProgramOptions) -> Result<wire::ProgramCmd> {
        let quota = if options.quota == 0 {
            self.limit
        } else {
            options.quota
        };
        if !(1..=self.limit).contains(&quota) {
            return Err("invalid V5 program quota".into());
        }
        let mut flags = 0u32;
        if self.stream {
            flags |= wire::PROG_FLAG_STREAM;
        }
        if !self.has_edma {
            flags |= wire::PROG_FLAG_NO_EDMA;
        }
        Ok(wire::ProgramCmd {
            prog_page: self.layout.prog_page.address() as u32,
            limit: self.limit,
            quota,
            head: options.head,
            flags,
            ci_policy: options.policy,
            eos: options.eos,
            stop_off: self.direct_feedback.stop_off,
            payload_off: self.direct_feedback.payload_off,
            payload_stride: self.direct_feedback.payload_stride,
            shared_base: self.layout.shared.address(),
            shared_bytes: self.layout.shared.bytes().try_into()?,
            sync: ProgramLayout::sync_pool(),
            edma_initial: 0,
            edma_delta: 1,
        })
    }

    /// Encode the immutable 4 KiB V5 program page and all quota-segmented
    /// 256-byte `LOOP_PROGRAM` commands starting at generation `first_seq`.
    pub fn encode_commands(
        &self,
        first_seq: u32,
        options: ProgramOptions,
    ) -> Result<([u32; wire::PROG_PAGE_WORDS], Vec<[u32; 64]>)> {
        let cmd = self.program_cmd(options)?;
        let flag = self.layout.flag.address() as u32;
        let page = wire::ProgramPage {
            mme: &self.mme_descs,
            ops: &self.ops,
            tables: &[],
        }
        .encode(cmd, first_seq, flag)
        .map_err(|e| e.to_string())?;
        let mut commands = Vec::new();
        for cursor in (0..self.limit).step_by(cmd.quota as usize) {
            let seq = first_seq
                .checked_add(commands.len() as u32)
                .ok_or("V5 command sequence wrap")?;
            commands.push(cmd.encode(seq, flag, cursor).map_err(|e| e.to_string())?);
        }
        Ok((page, commands))
    }

    /// Encode the gated eDMA ring page when `StepStage::Edma` is present.
    pub(super) fn edma_ring(&self, generation: u32) -> Result<Option<Vec<u8>>> {
        let Some(f) = self.feedback else {
            return Ok(None);
        };
        let total_edma = self
            .limit
            .checked_mul(self.counts.edma_per_step)
            .ok_or("eDMA repeat overflow")?;
        let shared = self.layout.shared;
        let ring = g2cf_proto::edma::Ring {
            initial: 0,
            repeat: total_edma,
            gate: Some(ID + 2),
            hbm: Window {
                base: shared.address(),
                bytes: shared.bytes().try_into()?,
                alignment: 128,
            },
            sram: Window::default(),
            host: Window::default(),
            entries: &[g2cf_proto::edma::Descriptor {
                src: f.first.address(),
                dst: self.layout.flag.address(),
                bytes: f.first.bytes().try_into()?,
                flags: g2cf_proto::edma::H2H,
                sob: ID + 3,
                delta: 1,
            }],
        };
        let words = if f.advance == 0 {
            ring.encode_gated_stream(generation)
        } else {
            ring.encode_strided_stream(generation, f.advance)
        }
        .map_err(|e| e.to_string())?;
        let mut image = bytes(&words);
        image.resize(PAGE as usize, 0);
        Ok(Some(image))
    }
}

/// Host durations around a verified run, excluding the dispatch itself.
/// Readback includes terminal timing analysis. Device time is reported by
/// the calibrated ARC timer separately in [`ProgramReport`].
#[derive(Debug)]
pub struct ProgramTiming {
    pub preflight: Duration,
    /// Exposed staging after accounting for simultaneous MME setup.
    pub staging: Duration,
    pub worker_setup: Duration,
    pub scheduler_check: Duration,
    pub mme_check: Duration,
    /// Exposed TPC verification time after accounting for `mme_check`.
    /// By default the scheduler reads the TPCs during the MME checks.
    pub tpc_check: Duration,
    pub sync_clear: Duration,
    pub readback: Duration,
}

/// Terminal, independently verified execution report from [`ProgramOwner`].
#[derive(Debug)]
pub struct ProgramReport {
    pub tokens: Vec<u32>,
    /// Tokens consumed while the scheduler had not yet acknowledged its command.
    pub live_tokens: u32,
    pub reused_images: bool,
    pub publications: usize,
    pub control: abi::Ctrl,
    pub trace: wire::V5Trace,
    pub mhz: f64,
    pub mailbox: Duration,
    pub dispatch: Duration,
    pub timing: ProgramTiming,
    /// Arithmetic mean across all completed step boundaries.
    pub gap_mean_us: f64,
    /// Percentile over the last 63 gaps available in the rolling trace.
    pub gap_p95_us: f64,
    pub mme_patched: u32,
    pub mme_skipped: u32,
    pub mme_passthrough: u32,
}
