// SPDX-License-Identifier: MIT OR Apache-2.0
//! Pure Gaudi 2 packet encoders. Addresses and lengths are in bytes.
//! Serialize each u32 little-endian in the order returned.
//!
//! Tier B field sources include the Gaudi 2 ARC scheduler, engine, common
//! and host packet headers in HCL, its scal.h and hl-thunk's
//! include/specs/gaudi2/gaudi2_packets.h. This targets the three-word
//! ALLOC_BARRIER_V2 ABI. Callers must keep allocations mapped through
//! completion and validate ownership, bounds, streams and pool mappings.

use std::fmt;

mod chain;
pub mod dag;
#[cfg(any(test, all(target_os = "linux", target_arch = "x86_64")))]
pub(crate) mod h6;
#[cfg(any(test, all(target_os = "linux", target_arch = "x86_64")))]
mod rot;
pub(crate) mod train;
pub use chain::MmeTpcMme;

#[path = "packets/engine.rs"]
mod engine;
#[path = "packets/sync.rs"]
mod sync;
pub use engine::{
    mme_context, mme_ecb, mme_program, mme_program_after, qman_nop, static_ecb, tpc_ecb,
};
pub use sync::{MonitorPlan, SyncPool, qman_fence3};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PacketError {
    Alignment,
    Address,
    Length,
    Completion,
    Job,
    Sync,
    Empty,
    /// The encoded image does not fit the free command run it was offered.
    /// The program itself may be valid. Offer a larger run, or release
    /// prepared programs and try again.
    CommandSpace,
    /// No free piece of the Compact run-table pool holds the program's table.
    /// The program itself may be valid. Release programs that hold tables, or
    /// use fewer runs, and try again. Nothing was prepared or changed.
    CompactTableSpace,
    /// A row pitch exceeds the 65,536 elements the MME firmware accepts.
    Pitch,
    /// The route words of a Compact train are not where the firmware reads
    /// them. All trains of a program index one array: a train that runs
    /// after `n` MME work descriptors needs its words at
    /// `route_base + 4 * n`, with room for one word per descriptor of the
    /// program inside one buffer. Ordinary products count as well.
    RouteBase,
    /// A Compact MME train cannot write output or route words inside a
    /// declared reuse span, and a routed FP32 product cannot touch one.
    RoutedReuse,
    /// The program needs more completions than one publication or window
    /// holds, and a product of several tiles takes more than one of them.
    /// Names the product with the most. [Self::Completion] is the same
    /// limit without such a product.
    Tiles {
        /// Index of the product in the caller's node list.
        node: usize,
        tiles: u32,
        /// Completions of the work lists that hold these tiles.
        completions: u32,
        /// All completions that would have to share the publication.
        total: u32,
        /// The most that one publication or window can hold.
        limit: u32,
    },
    /// The kernel text loses a scalar register write, because an
    /// auto-incrementing local access through the register follows it
    /// directly. Names both byte offsets.
    StaleAddress(crate::tpc::StaleAddress),
    /// The TPC ELF's `.tpc_metadata` section sets a non-zero `partialStore`
    /// tensor bitmask (for example from `ST_TNSR_SQZ`, `st_tnsr_partial`, or
    /// `st_g`). Direct-SCAL TPC launches program fixed `TENSOR_CONFIG` fields
    /// without applying `.tpc_metadata` `partialStore` bitmasks, and Gaudi 2
    /// (Gen4) lacks `ST_TNSR_SQZ_FLUSH` / `SW_FLUSH`, so such kernels can pass
    /// simulation yet silently diverge on silicon.
    PartialStore(u16),
    /// This DAG compilation path does not support external exchange nodes
    /// (`Operation::ExternalSignal` / `Operation::ExternalWait`).
    UnsupportedExchangePath,
    /// Validation error on an external multi-card exchange node or plan.
    Exchange(dag::ExchangeError),
}

impl fmt::Display for PacketError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match *self {
            Self::Tiles {
                node,
                tiles,
                completions,
                total,
                limit,
            } => {
                return write!(
                    f,
                    "{total} completions exceed the limit of {limit}, and the {tiles} tiles \
                     of the product at node {node} take {completions} of them"
                );
            }
            Self::StaleAddress(p) => {
                return write!(
                    f,
                    "the auto-increment through S{0} at byte {1:#x} of the kernel text directly \
                     follows a write of S{0} at byte {2:#x} and would use the old value; put \
                     another instruction between them",
                    p.register, p.reader, p.writer
                );
            }
            Self::PartialStore(mask) => {
                return write!(
                    f,
                    "TPC ELF .tpc_metadata sets partialStore={mask:#06x} (e.g. ST_TNSR_SQZ / \
                     partial store), which is unsupported on Direct-SCAL TPC loads: TENSOR_CONFIG \
                     uses fixed fields without applying partialStore metadata and Gaudi 2 (Gen4) \
                     lacks ST_TNSR_SQZ_FLUSH / SW_FLUSH"
                );
            }
            Self::Alignment => "invalid CCB alignment or byte PI",
            Self::Address => "invalid, unaligned or wrapping device address",
            Self::Length => "invalid packet length or count",
            Self::Completion => "invalid completion group index or target",
            Self::Job => "unsupported job or engine group combination",
            Self::Sync => "invalid Sync Manager resource or threshold",
            Self::Empty => "empty command buffer",
            Self::CommandSpace => "insufficient free shared HBM command pages",
            // Unchanged text, for callers that matched on it.
            Self::CompactTableSpace => "insufficient contiguous Compact MME table pages",
            Self::Pitch => "row pitch exceeds the 65,536 element limit of Compact MME runs",
            Self::RouteBase => {
                "Compact route words not at route_base + 4 * preceding MME work descriptors in one buffer"
            }
            Self::RoutedReuse => {
                "Compact MME output, route words and routed FP32 products cannot overlap a reused span"
            }
            Self::UnsupportedExchangePath => {
                "this DAG compilation path does not support external exchange nodes"
            }
            Self::Exchange(e) => return write!(f, "{e}"),
        })
    }
}
impl std::error::Error for PacketError {}
type Result<T> = std::result::Result<T, PacketError>;

// Gaudi 2 Linux driver gaudi2.h and gaudi2P.h.
// Each span stays in SRAM or in SCAL's HBM VA aperture.
fn device_span(start: u64, bytes: u32) -> bool {
    const SRAM: u64 = 0x1000_ffff_fd00_0000;
    let Some(end) = start.checked_add(u64::from(bytes)) else {
        return false;
    };
    bytes > 0
        && ((start >= SRAM && end <= SRAM + 0x0300_0000)
            || (start >= 0x1001_5000_0000_0000 && end <= 0x1001_7000_0000_0000))
}

// A host VA span cannot reach the virtual MSI-X aperture.
fn host_span(start: u64, bytes: u32) -> bool {
    let Some(end) = start.checked_add(u64::from(bytes)) else {
        return false;
    };
    bytes > 0
        && start >= 0xfff0_0000_0000_0000
        && end <= 0xfff1_0000_0000_0000
        && (end <= 0xfff0_77ff_ffff_0000 || start >= 0xfff0_7800_0000_0000)
}

// Stock hbm_shared and host_shared. Also verify the actual pool coreBase.
fn core_span(start: u32, bytes: u32) -> bool {
    matches!(start >> 28, 5 | 9) && bytes <= 0x1000_0000 - (start & 0x0fff_ffff)
}

/// Copied from the selected SCAL completion group's infoV3.
#[derive(Clone, Copy, Debug)]
pub struct Completion {
    pub index: u32,
    pub tdr: bool,
    /// The effective SCAL force-order credit, zero when ordering is disabled.
    /// Add this once to ALLOC_BARRIER_V2, never to a PDMA or host wait.
    pub force_order_inc: u32,
}

#[derive(Clone, Copy, Debug)]
pub enum Direction {
    HostToDevice,
    DeviceToHost,
    DeviceToDevice,
}

/// Both endpoints are device-visible VAs, including the pinned host side.
#[derive(Clone, Copy, Debug)]
pub struct Transfer {
    pub src: u64,
    pub dst: u64,
    pub bytes: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Group {
    Mme = 0,
    Tpc = 1,
    /// SCAL_EDMA_COMPUTE_GROUP. Excludes the three networking engines.
    Edma = 2,
}

impl Group {
    fn context_bytes(self) -> u32 {
        match self {
            Self::Mme => 36,
            Self::Tpc => 88,
            Self::Edma => 0, // Static LIN_DMA programs only.
        }
    }

    fn engines(self) -> u32 {
        match self {
            Self::Mme => 2,
            Self::Tpc => 24,
            Self::Edma => 5,
        }
    }

    // Stock HL-225. Each MME contributes both memory completion signals.
    fn expected_completions(self) -> u32 {
        self.engines() * if self == Self::Mme { 2 } else { 1 }
    }
}

/// One dynamic list and either a broadcast or one static list per engine.
/// For a WD job initialize SCAL with ARC_FW_GAUDI2_SYNC_SCHEME and pass
/// the full device VA of the shared context whose low word equals the
/// buffer's ARC core address.
#[derive(Clone, Copy, Debug)]
pub struct Job {
    pub group: Group,
    pub program: u64,
    /// Size of one program. Per-engine programs must be contiguous.
    pub program_bytes: u32,
    pub context: Option<u64>,
    /// Core address of the first (dynamic) chunk.
    pub ecb: u32,
    pub per_engine: bool,
    /// scal_cluster_get_info().numCompletions for this group.
    pub completions: u32,
}

impl Job {
    // Programs fit before a low-word carry and ARC regions never wrap.
    fn validate(&self) -> Result<()> {
        if self.per_engine && self.group == Group::Tpc
            || self.group == Group::Edma
                && (!self.per_engine
                    || self.context.is_some()
                    || !device_span(self.program, self.program_bytes)
                    || self.ecb >> 28 != 5)
        {
            return Err(PacketError::Job);
        }
        engine::check_program_length(self.program_bytes)?;
        let programs = if self.per_engine {
            self.group.engines()
        } else {
            1
        };
        let size = self.program_bytes * programs;
        if !self.program.is_multiple_of(8)
            || !(device_span(self.program, size) || host_span(self.program, size))
            || (self.program as u32).checked_add(size - 1).is_none()
            || !self.ecb.is_multiple_of(256)
            || !core_span(self.ecb, 256 * (programs + 1))
        {
            return Err(PacketError::Address);
        }
        if let Some(ctx) = self.context {
            let len = self.group.context_bytes();
            if ctx % 4 != 0
                || !core_span(ctx as u32, len)
                || !match (ctx as u32) >> 28 {
                    5 => device_span(ctx, len),
                    9 => host_span(ctx, len),
                    _ => false,
                }
            {
                return Err(PacketError::Address);
            }
        }
        Ok(())
    }
}

/// Scheduler commands for one exclusive SCAL ring. No packet may
/// straddle a 256-byte firmware fetch. A ring whose size is a multiple of
/// 256 may wrap between packets. Keep one quantum free and never overwrite
/// an outstanding submission. Pass the byte PI to scal_stream_submit.
#[derive(Debug)]
pub struct Ccb {
    words: Vec<u32>,
    start: u32,
    quantum: u32,
    requires_drain: bool,
}

impl Ccb {
    /// Use byte counts from scal_stream_get_info after binding the ring.
    pub fn new(pi: u32, command_alignment: u32, submission_alignment: u32) -> Result<Self> {
        if command_alignment != 256
            || !submission_alignment.is_power_of_two()
            || submission_alignment > 256
            || !pi.is_multiple_of(submission_alignment.max(4))
        {
            return Err(PacketError::Alignment);
        }
        Ok(Self {
            words: Vec::new(),
            start: pi % 256,
            quantum: submission_alignment.max(4),
            requires_drain: false,
        })
    }

    fn pad(&mut self, bytes: u32) {
        if bytes != 0 {
            let count = bytes / 4 - 1;
            self.words.push(5 | (count << 5));
            self.words.resize(self.words.len() + count as usize, 0);
        }
    }

    fn push(&mut self, command: &[u32]) {
        // Padding preserves PI alignment and every packet fits one fetch.
        let remaining = 256 - (self.start + (self.words.len() % 64) as u32 * 4) % 256;
        debug_assert!(command.len() <= 64);
        if command.len() * 4 > remaining as usize {
            self.pad(remaining);
        }
        self.words.extend_from_slice(command);
    }

    /// One PDMA_BATCH_TRANSFER, one CG increment for the entire batch.
    /// USER_DATA uses fragmentation. Both D2D and D2H use PDMA_RX in the
    /// stock Gaudi 2 configuration. Use matching stream and CG handles.
    pub fn pdma(&mut self, dir: Direction, cg: Completion, transfers: &[Transfer]) -> Result<()> {
        if self.requires_drain {
            return Err(PacketError::Sync);
        }
        if cg.index >= 16 {
            return Err(PacketError::Completion);
        }
        if !(1..=4).contains(&transfers.len()) {
            return Err(PacketError::Length);
        }
        let (group, direction) = match dir {
            Direction::HostToDevice => (5, 1),
            Direction::DeviceToHost => (6, 0),
            Direction::DeviceToDevice => (6, 2),
        };
        let mut packet = [0u32; 4 + 5 * 4];
        packet[0] = 8 | (group << 5) | (u32::from(cg.tdr) << 9) | (1 << 10);
        packet[1] = (direction << 4) | ((transfers.len() as u32) << 18);
        packet[3] = cg.index;
        for (words, &Transfer { src, dst, bytes }) in packet[4..].chunks_exact_mut(5).zip(transfers)
        {
            let valid = match dir {
                Direction::HostToDevice => host_span(src, bytes) && device_span(dst, bytes),
                Direction::DeviceToHost => device_span(src, bytes) && host_span(dst, bytes),
                Direction::DeviceToDevice => {
                    device_span(src, bytes)
                        && device_span(dst, bytes)
                        && src.abs_diff(dst) >= u64::from(bytes)
                }
            };
            if !valid {
                return Err(PacketError::Address);
            }
            words.copy_from_slice(&[
                bytes,
                src as u32,
                (src >> 32) as u32,
                dst as u32,
                (dst >> 32) as u32,
            ]);
        }
        self.push(&packet[..4 + 5 * transfers.len()]);
        Ok(())
    }

    /// Dispatch once per group inside one outer barrier. Wait for one CG
    /// increment regardless of job count. No inter-group ordering is
    /// implied. Use [`MmeTpcMme`] for the dependent three-stage sequence.
    pub fn compute(&mut self, stream_index: u32, cg: Completion, jobs: &[Job]) -> Result<()> {
        if jobs.iter().any(|j| j.per_engine && j.context.is_none()) {
            return Err(PacketError::Job);
        }
        self.compute_lists(stream_index, cg, jobs)
    }

    // Only the checked DAG encoder also emits paired static-only MME lists.
    fn compute_lists(&mut self, stream_index: u32, cg: Completion, jobs: &[Job]) -> Result<()> {
        match jobs {
            [a] => self.compute_lists_dispatch(stream_index, cg, &[(*a, 1, 1)]),
            [a, b] => self.compute_lists_dispatch(stream_index, cg, &[(*a, 1, 1), (*b, 1, 1)]),
            _ => Err(PacketError::Job),
        }
    }

    pub(crate) fn compute_lists_dispatch(
        &mut self,
        stream_index: u32,
        cg: Completion,
        jobs: &[(Job, u32, u32)],
    ) -> Result<()> {
        if self.requires_drain {
            return Err(PacketError::Sync);
        }
        if stream_index >= 3
            || !(1..=3).contains(&jobs.len())
            || jobs
                .iter()
                .enumerate()
                .any(|(i, (job, ..))| jobs[..i].iter().any(|(prev, ..)| prev.group == job.group))
        {
            return Err(PacketError::Job);
        }
        let mut groups = 0;
        // Include the predecessor credit exactly once and fit 14 bits.
        let mut target = cg.force_order_inc;
        for (i, &(job, dynamic_chunks, static_chunks)) in jobs.iter().enumerate() {
            job.validate()?;
            if dynamic_chunks == 0
                || static_chunks == 0
                || dynamic_chunks > 0xffff
                || static_chunks > 0xffff
            {
                return Err(PacketError::Length);
            }
            let ecb_chunks = dynamic_chunks
                .checked_add(
                    static_chunks
                        .checked_mul(if job.per_engine {
                            job.group.engines()
                        } else {
                            1
                        })
                        .ok_or(PacketError::Length)?,
                )
                .ok_or(PacketError::Length)?;
            let ecb_bytes = ecb_chunks.checked_mul(256).ok_or(PacketError::Length)?;
            if !core_span(job.ecb, ecb_bytes) {
                return Err(PacketError::Address);
            }
            if cg.index >= 16 || job.completions != job.group.expected_completions() {
                return Err(PacketError::Completion);
            }
            groups |= (job.group as u32) << (8 * i);
            target = target
                .checked_add(job.completions)
                .filter(|&n| n < 0x4000)
                .ok_or(PacketError::Completion)?;
        }
        for &(job, _, _) in jobs {
            // Initialize the static CQ upper
            // word via PATCHING (0) even without a separate patching blob.
            // EXECUTE (1) shares the full VA. DYNAMIC (2) is ARC-readable.
            let mut update = [
                9 | (2 << 5) | (1 << 8) | (0x10 << 16),
                job.group as u32,
                job.program as u32,
                (job.program >> 32) as u32,
                job.program as u32,
                (job.program >> 32) as u32,
                0,
                0,
            ];
            if let Some(ctx) = job.context {
                update[0] = 9 | (3 << 5) | (1 << 8) | (0x210 << 16);
                update[6] = ctx as u32;
                update[7] = (ctx >> 32) as u32;
                self.push(&update);
            } else {
                self.push(&update[..6]);
            }
        }
        let count = jobs.len() as u32;
        // Allocate and release a firmware-owned SO set for WD jobs. Leave
        // b2b_exec_with_no_fence clear. Watchdog advances on dispatch only.
        let so_set = if jobs.iter().any(|(j, _, _)| j.context.is_some()) {
            3 << 23
        } else {
            0
        };
        self.push(&[
            6 | (cg.index << 5) | (target << 9) | so_set | (count << 28),
            groups,
            0,
        ]);
        for &(job, dynamic_chunks, static_chunks) in jobs {
            let single = u32::from(static_chunks == 1) | (u32::from(dynamic_chunks == 1) << 1);
            self.push(&[
                7 | (stream_index << 7) | ((job.group as u32) << 10) | (single << 14),
                dynamic_chunks | ((u32::from(job.per_engine) * static_chunks) << 16),
                job.ecb,
            ]);
        }
        self.push(&[3 | (u32::from(cg.tdr) << 5) | (count << 24), groups]);
        Ok(())
    }

    /// Seal the stream with scheduler NOP padding to the submission quantum.
    pub fn finish(mut self) -> Result<Vec<u32>> {
        if self.words.is_empty() {
            return Err(PacketError::Empty);
        }
        let tail = (self.words.len() % 64) as u32 * 4;
        self.pad((256 - tail) % self.quantum);
        Ok(self.words)
    }
}

#[cfg(test)]
#[path = "packets/tests.rs"]
mod tests;
