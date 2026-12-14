// SPDX-License-Identifier: MIT OR Apache-2.0
//! Clean-room host support for Gaudi 2 Stage-5 PDMA Engine ARC firmware
//! (`eng_g2cf_pdma_rx` on `PDMA_0` / ARC 41 and `eng_g2cf_pdma_tx` on
//! `PDMA_1` / ARC 42).
//!
//! Covers SCAL 1.24.2 placement and direction mappings, checked descriptor-ring
//! construction, evidenced DCCM queue batch encoding, conservative retirement
//! and fault-refusal tracking, and offline packed-image verification.
//! Importing this module performs zero device access.

pub mod capture;
pub mod device;
pub mod queue;
pub mod reduce_receipt;

use g2cf_proto::arc_engine::{ArcContainerHeader, ArcImageKind};
use g2cf_proto::pdma::{
    self, ABI, CTRL_OFFSET, Ctrl, Desc, Direction, FAULT_BAD_ADDR, FAULT_BAD_CTRL,
    FAULT_BAD_DIRECTION, FAULT_BAD_RING, FAULT_BAD_SOB_INIT, FAULT_BAD_WATCHDOG,
    FAULT_GATE_TIMEOUT, GROUP_RX, GROUP_SCALEOUT_RECV, GROUP_SCALEOUT_SEND, GROUP_TX_CMD,
    GROUP_TX_DATA, MAGIC, MODE_RING, MODE_STOCK_QUEUE, PDMA0_DCCM_ADDR, PDMA1_DCCM_ADDR,
    PdmaWindow, QueueBatch, QueueTransfer, RING_BYTES, RING_ENTRIES, RING_MAGIC, Role, STATE_FAULT,
    ValidationError, chunk_bytes_valid, ring_core_addr_valid,
};

/// Embedded SCAL 1.24.2 JSON Patch overrides for opt-in Stage-5 PDMA images.
pub const OVERRIDE_BOTH_JSON: &str = include_str!("../pdma.json");
pub const OVERRIDE_RX_JSON: &str = include_str!("../pdma_rx.json");
pub const OVERRIDE_TX_JSON: &str = include_str!("../pdma_tx.json");

/// Tier B Gaudi 2 SCAL DCCM queue binding for one PDMA cluster queue.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QueueBinding {
    pub index: u32,
    pub scheduler: &'static str,
    pub dup_trigger: &'static str,
    pub group_name: &'static str,
    pub group_id: u32,
}

/// Tier B Gaudi 2 SCAL stream-set routing to a PDMA cluster and direction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreamSetRouting {
    pub stream_prefix: &'static str,
    pub streams_nr: u32,
    pub role: Role,
    pub queue_index: u32,
    pub group_id: u32,
    pub direction: Direction,
    pub default_fragmented: bool,
}

/// Static Tier B topology descriptor for one Gaudi 2 PDMA engine cluster.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EnginePlacement {
    pub role: Role,
    pub engine_name: &'static str,
    pub cluster_name: &'static str,
    pub cluster_index_1_24_2: usize,
    pub stock_binary: &'static str,
    pub g2cf_binary: &'static str,
    pub arc_cpu_id: u32,
    pub eng_type: u32,
    pub dccm_addr: u64,
    pub kmd_pqf_enable_mask: u32,
    pub arc_reserved_cp_mask: u32,
    pub queues: &'static [QueueBinding],
}

pub const PDMA_RX_QUEUES: &[QueueBinding] = &[
    QueueBinding {
        index: 0,
        scheduler: "compute_media_scheduler",
        dup_trigger: "DATAQ_7_0",
        group_name: "PDMA_RX_GROUP",
        group_id: GROUP_RX,
    },
    QueueBinding {
        index: 1,
        scheduler: "scaleout_send",
        dup_trigger: "DATAQ_1_0",
        group_name: "PDMA_NETWORK_SCALE_OUT_SEND_GROUP",
        group_id: GROUP_SCALEOUT_SEND,
    },
];

pub const PDMA_TX_QUEUES: &[QueueBinding] = &[
    QueueBinding {
        index: 0,
        scheduler: "compute_media_scheduler",
        dup_trigger: "DUP_TRIGGER_PDMA_0",
        group_name: "PDMA_TX_DATA_GROUP",
        group_id: GROUP_TX_DATA,
    },
    QueueBinding {
        index: 1,
        scheduler: "scaleout_receive",
        dup_trigger: "DUP_TRIGGER_PDMA_1",
        group_name: "PDMA_NETWORK_SCALE_OUT_RECV_GROUP",
        group_id: GROUP_SCALEOUT_RECV,
    },
    QueueBinding {
        index: 2,
        scheduler: "compute_media_scheduler",
        dup_trigger: "DUP_TRIGGER_PDMA_2",
        group_name: "PDMA_TX_CMD_GROUP",
        group_id: GROUP_TX_CMD,
    },
];

pub const PDMA_RX_PLACEMENT: EnginePlacement = EnginePlacement {
    role: Role::Rx,
    engine_name: "PDMA_0",
    cluster_name: "pdma_rx",
    cluster_index_1_24_2: 4,
    stock_binary: "eng_pdma_rx",
    g2cf_binary: "eng_g2cf_pdma_rx",
    arc_cpu_id: pdma::ARC_RX,
    eng_type: pdma::ENG_TYPE_RX,
    dccm_addr: PDMA0_DCCM_ADDR,
    // Tier B gaudi2_masks.h PDMA0_QMAN_ENABLE: PQF[1:0] host/KMD, CP2/CP3 + CP4(ARC_CQ) for ARC.
    kmd_pqf_enable_mask: 0x3,
    arc_reserved_cp_mask: (1 << 2) | (1 << 3) | (1 << 4),
    queues: PDMA_RX_QUEUES,
};

pub const PDMA_TX_PLACEMENT: EnginePlacement = EnginePlacement {
    role: Role::Tx,
    engine_name: "PDMA_1",
    cluster_name: "pdma_tx",
    cluster_index_1_24_2: 5,
    stock_binary: "eng_pdma_tx",
    g2cf_binary: "eng_g2cf_pdma_tx",
    arc_cpu_id: pdma::ARC_TX,
    eng_type: pdma::ENG_TYPE_TX,
    dccm_addr: PDMA1_DCCM_ADDR,
    // Tier B gaudi2_masks.h PDMA1_QMAN_ENABLE: PQF[0] host/KMD, CP1/CP2/CP3 + CP4(ARC_CQ) for ARC.
    kmd_pqf_enable_mask: 0x1,
    arc_reserved_cp_mask: (1 << 1) | (1 << 2) | (1 << 3) | (1 << 4),
    queues: PDMA_TX_QUEUES,
};

/// Tier B Gaudi 2 Synapse/SCAL compute-scheduler stream sets routed to PDMA_0 / PDMA_1.
pub const COMPUTE_STREAM_ROUTING: &[StreamSetRouting] = &[
    StreamSetRouting {
        stream_prefix: "pdma_rx",
        streams_nr: 3,
        role: Role::Rx,
        queue_index: 0,
        group_id: GROUP_RX,
        direction: Direction::Dev2Host,
        default_fragmented: true,
    },
    StreamSetRouting {
        stream_prefix: "pdma_device2device",
        streams_nr: 3,
        role: Role::Rx,
        queue_index: 0,
        group_id: GROUP_RX,
        direction: Direction::Dev2Dev,
        default_fragmented: true,
    },
    StreamSetRouting {
        stream_prefix: "pdma_tx",
        streams_nr: 3,
        role: Role::Tx,
        queue_index: 0,
        group_id: GROUP_TX_DATA,
        direction: Direction::Host2Dev,
        default_fragmented: true,
    },
    StreamSetRouting {
        stream_prefix: "pdma_tx_commands",
        streams_nr: 3,
        role: Role::Tx,
        queue_index: 2,
        group_id: GROUP_TX_CMD,
        direction: Direction::Host2Dev,
        default_fragmented: false,
    },
];

pub const fn placement(role: Role) -> &'static EnginePlacement {
    match role {
        Role::Rx => &PDMA_RX_PLACEMENT,
        Role::Tx => &PDMA_TX_PLACEMENT,
    }
}

/// Host publication words for a single `ctrl.seq` doorbell transaction.
/// Publish `mode`, `ring_addr`, `ring_bytes`, `default_chunk` first, fence,
/// then publish `seq` last.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ControlPublication {
    pub mode: u32,
    pub ring_addr: u32,
    pub ring_bytes: u32,
    pub default_chunk: u32,
    pub seq: u32,
}

impl ControlPublication {
    pub fn stock_queue_config(seq: u32, default_chunk: u32) -> Result<Self, ValidationError> {
        if seq == 0 || !chunk_bytes_valid(default_chunk) {
            return Err(ValidationError::BadCtrl);
        }
        Ok(Self {
            mode: MODE_STOCK_QUEUE,
            ring_addr: 0,
            ring_bytes: 0,
            default_chunk,
            seq,
        })
    }

    pub fn ring_submit(
        seq: u32,
        ring_addr: u32,
        default_chunk: u32,
    ) -> Result<Self, ValidationError> {
        if seq == 0 || !ring_core_addr_valid(ring_addr) || !chunk_bytes_valid(default_chunk) {
            return Err(ValidationError::BadCtrl);
        }
        Ok(Self {
            mode: MODE_RING,
            ring_addr,
            ring_bytes: RING_BYTES as u32,
            default_chunk,
            seq,
        })
    }
}

/// Checked builder for `g2cf_proto::pdma::Ring`.
#[derive(Clone, Debug)]
pub struct RingBuilder {
    ring: pdma::Ring,
    role: Role,
}

impl RingBuilder {
    pub fn new(role: Role, seq: u32) -> Self {
        Self {
            ring: pdma::Ring {
                magic: RING_MAGIC,
                seq,
                end_seq: seq,
                role: role as u32,
                count: 0,
                repeat: 1,
                ..pdma::Ring::default()
            },
            role,
        }
    }

    pub fn hbm_window(mut self, base: u64, bytes: u32, alignment: u32) -> Self {
        self.ring.hbm = PdmaWindow {
            base,
            bytes,
            alignment,
        };
        self
    }

    pub fn sram_window(mut self, base: u64, bytes: u32, alignment: u32) -> Self {
        self.ring.sram = PdmaWindow {
            base,
            bytes,
            alignment,
        };
        self
    }

    pub fn host_window(mut self, base: u64, bytes: u32, alignment: u32) -> Self {
        self.ring.host = PdmaWindow {
            base,
            bytes,
            alignment,
        };
        self
    }

    pub fn repeat(mut self, repeat: u32) -> Self {
        self.ring.repeat = repeat;
        self
    }

    pub fn initial_sob(mut self, initial: u32) -> Self {
        self.ring.initial = initial;
        self
    }

    pub fn gate_sob(mut self, gate_sob_id: u32) -> Self {
        self.ring.gate = gate_sob_id.saturating_add(1);
        self
    }

    pub fn chunk_bytes(mut self, chunk_bytes: u32) -> Self {
        self.ring.chunk_bytes = chunk_bytes;
        self
    }

    pub fn strides(mut self, src_stride: u32, dst_stride: u32) -> Self {
        self.ring.src_stride = src_stride;
        self.ring.dst_stride = dst_stride;
        self
    }

    pub fn watchdog_cg(mut self, cg_idx: u32) -> Self {
        self.ring.watchdog_cg = cg_idx.saturating_add(1);
        self
    }

    /// Encode the exclusive clear-receipt SOB ID (`1 + clear_sob`) in `reserved[0]`.
    /// Accepted ONLY by [`Self::build_tx_reduce_receipt`] for reduction rings.
    pub fn clear_sob(mut self, clear_sob: u32) -> Self {
        self.ring.reserved[0] = clear_sob.saturating_add(1);
        self
    }

    pub fn push(mut self, desc: Desc) -> Result<Self, ValidationError> {
        let idx = self.ring.count as usize;
        if idx >= RING_ENTRIES {
            return Err(ValidationError::BadRing);
        }
        self.ring.entry[idx] = desc;
        self.ring.count += 1;
        Ok(self)
    }

    /// Preflight-validate the complete ring before returning it for host/HBM staging.
    pub fn build(self) -> Result<pdma::Ring, ValidationError> {
        self.ring.validate(self.role, self.ring.seq)?;
        Ok(self.ring)
    }

    /// Opt-in preflight validation for the receipt-ordered one-descriptor,
    /// single-fragment TX H2D HBM-only FP32 ADD image (`caps == 0x11FE`).
    pub fn build_tx_reduce_receipt(self) -> Result<pdma::Ring, ValidationError> {
        if self.role != Role::Tx {
            return Err(ValidationError::BadDirection);
        }
        self.ring
            .validate_tx_reduce_receipt(self.role, self.ring.seq)?;
        Ok(self.ring)
    }
}

/// Control-block outcome for a published ring sequence. Use
/// [`RingFlight::confirm_receipt`] to also check physical completion.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Retirement {
    /// Sequence acknowledged without a fault or trap. Cancellation can
    /// produce a shorter prefix, including zero completed operations.
    RetiredClean {
        completed_ops: u32,
        issued_chunks: u32,
    },
    /// Firmware rejected the sequence during preflight or initial SOB check BEFORE
    /// issuing any QMAN DMA transfer, or exited cleanly at a gate boundary after
    /// all prior transfers physically retired. A gate fault can leave a
    /// completed prefix in the destination. Check the operation and chunk
    /// deltas against the physical receipt before releasing any buffers.
    /// The engine is now in `STATE_FAULT` and requires reset/re-init for new work.
    RefusedNoInflight { fault: u32, detail: u32, aux: u32 },
    /// Sequence has not finished yet (engine still READY and ack < seq).
    InProgress,
    /// Conservative refusal: firmware faulted or trapped while DMA may have been
    /// in flight, or control telemetry is inconsistent/corrupted. Caller MUST keep
    /// all pinned host/device buffers mapped until device/SCAL teardown!
    UnsafeKeepPinned {
        state: u32,
        fault: u32,
        detail: u32,
        aux: u32,
    },
}

/// A terminal PDMA generation and the exact prefix reflected in its
/// physical completion counter. All counts are relative to the start
/// of this generation. A fault can leave a nonempty prefix.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RingReceipt {
    pub status: Retirement,
    pub repeats: u32,
    pub completed_ops: u32,
    pub issued_chunks: u32,
}

/// Captures the complete expected retirement boundary of one ring.
/// The caller owns the command page, buffers, completion SOB and gate
/// exclusively from preflight through the second terminal control read.
#[derive(Debug, PartialEq, Eq)]
pub struct RingFlight {
    role: Role,
    clear_sob: Option<u32>,
    seq: u32,
    ring_addr: u32,
    default_chunk: u32,
    before: Ctrl,
    batch: u32,
    fragments: u32,
    max_ops: u32,
    max_chunks: u32,
    gated: bool,
    completion: u32,
    initial: u32,
    increment: u32,
    last_bytes: u32,
    last_source: u32,
}

impl RingFlight {
    /// Keep the currently installed queue chunk size. Use `from_publication`
    /// when also updating that setting in the ring doorbell transaction.
    pub fn from_submission(
        role: Role,
        before: &Ctrl,
        ring: &pdma::Ring,
        ring_addr: u32,
    ) -> Result<Self, ValidationError> {
        let command = ControlPublication::ring_submit(ring.seq, ring_addr, before.default_chunk)?;
        Self::from_publication(role, before, ring, command)
    }

    /// Track exactly the words being published. For a queue-to-ring handoff
    /// first stop the queue producers and obtain an idle configuration ACK.
    /// The ARC rechecks all queues before loading the ring and the receipt
    /// proof rejects any intervening queue progress.
    pub fn from_publication(
        role: Role,
        before: &Ctrl,
        ring: &pdma::Ring,
        command: ControlPublication,
    ) -> Result<Self, ValidationError> {
        Self::from_publication_caps(role, false, before, ring, command)
    }

    /// Opt-in retirement tracker for the receipt-ordered TX H2D FP32 ADD image
    /// (`caps == TX_REDUCE_RECEIPT_CAPS`, `0x11FE`). Ordinary TX, stock queue
    /// and RX images require their own retirement protocols.
    pub fn from_tx_reduce_receipt_publication(
        before: &Ctrl,
        ring: &pdma::Ring,
        command: ControlPublication,
    ) -> Result<Self, ValidationError> {
        Self::from_publication_caps(Role::Tx, true, before, ring, command)
    }

    fn from_publication_caps(
        role: Role,
        allow_reduce: bool,
        before: &Ctrl,
        ring: &pdma::Ring,
        command: ControlPublication,
    ) -> Result<Self, ValidationError> {
        let ring_addr = command.ring_addr;
        let ready = if allow_reduce {
            role == Role::Tx && before.is_ready_for_tx_reduce_receipt()
        } else {
            before.is_ready_for(role)
        };
        if !ready
            || before.seq != before.ack
            || before.ack.checked_add(1) != Some(ring.seq)
            || command
                != ControlPublication::ring_submit(ring.seq, ring_addr, command.default_chunk)?
            || before.queue_cmds > before.completed_ops
            || !match before.mode {
                MODE_STOCK_QUEUE => {
                    before.ring_addr == 0
                        && before.ring_bytes == 0
                        && (before.seq != 0
                            || (before.issued_chunks == 0
                                && before.completed_ops == 0
                                && before.credit_returns == 0))
                }
                MODE_RING => {
                    before.seq != 0
                        && ring_core_addr_valid(before.ring_addr)
                        && before.ring_bytes == RING_BYTES as u32
                }
                _ => false,
            }
        {
            return Err(ValidationError::BadCtrl);
        }
        if allow_reduce {
            ring.validate_tx_reduce_receipt(role, ring.seq)?;
        } else {
            ring.validate(role, ring.seq)?;
        }
        let fragments = ring.chunks_per_repeat()?;
        let max_ops = ring
            .count
            .checked_mul(ring.repeat)
            .ok_or(ValidationError::BadRing)?;
        before
            .completed_ops
            .checked_add(max_ops)
            .ok_or(ValidationError::BadCtrl)?;
        let max_chunks = fragments
            .checked_mul(ring.repeat)
            .ok_or(ValidationError::BadRing)?;
        before
            .issued_chunks
            .checked_add(max_chunks)
            .ok_or(ValidationError::BadCtrl)?;
        let last = ring.entry[ring.count as usize - 1];
        let is_reduce = allow_reduce && last.is_reduce_fp32_add();
        let clear_sob = if is_reduce {
            Some(ring.reduce_clear_sob().ok_or(ValidationError::BadRing)?)
        } else {
            None
        };
        let op_kind = if is_reduce {
            pdma::OP_KIND_REDUCE_FP32_ADD
        } else if last.is_memset() {
            pdma::OP_KIND_MEMSET
        } else {
            pdma::OP_KIND_COPY
        };
        Ok(Self {
            role,
            clear_sob,
            seq: ring.seq,
            ring_addr,
            default_chunk: command.default_chunk,
            before: *before,
            batch: ring.count,
            fragments,
            max_ops,
            max_chunks,
            gated: ring.gate != 0,
            completion: last.sob,
            initial: ring.initial,
            // Validation bounds even the repeated sum to 15 bits.
            increment: ring.entry[..ring.count as usize]
                .iter()
                .map(|d| d.delta)
                .sum(),
            last_bytes: last.bytes,
            last_source: ((ring.count - 1) << 16)
                | ((last.flags & pdma::DESC_DIR_MASK) << 8)
                | op_kind,
        })
    }

    fn pinned(c: &Ctrl) -> Retirement {
        Retirement::UnsafeKeepPinned {
            state: c.state,
            fault: c.fault,
            detail: c.fault_detail,
            aux: c.fault_aux,
        }
    }

    /// Require two separate MMIO observations before accepting a terminal
    /// result. The heartbeat is the only field allowed to change between reads.
    pub fn confirm(&self, first: &Ctrl, second: &Ctrl) -> Retirement {
        let status = self.evaluate(first);
        if status == Retirement::InProgress {
            return status;
        }
        if *second
            != (Ctrl {
                heartbeat: second.heartbeat,
                ..*first
            })
        {
            return Self::pinned(second);
        }
        status
    }

    /// Expected full counter value after a whole number of iterations.
    /// Returns `None` beyond the published repeat limit.
    pub fn expected_receipt(&self, repeats: u32) -> Option<u32> {
        if repeats > self.max_ops / self.batch {
            return None;
        }
        self.initial
            .checked_add(repeats.checked_mul(self.increment)?)
    }

    /// Read `first`, the raw physical completion SOB, then `second` in
    /// that order while retaining exclusive ownership. `sob` is the
    /// absolute SM0..3 index from the ring, not a local pool offset.
    ///
    /// `None` means retirement is unproven. Keep all mappings pinned.
    /// On success inspect `status` and `repeats` before consuming output,
    /// and verify any other resources shared with the flight separately.
    /// This check cannot prove that another worker has stopped.
    pub fn confirm_receipt(
        &self,
        first: &Ctrl,
        sob: u32,
        raw: u32,
        second: &Ctrl,
    ) -> Option<RingReceipt> {
        // Reduction flights require BOTH DMA_CORE WRCOMP and causally subsequent
        // clear_sob confirmation via confirm_reduce_receipt().
        if self.clear_sob.is_some() {
            return None;
        }
        let status = self.confirm(first, second);
        if sob != self.completion
            || !matches!(
                status,
                Retirement::RetiredClean { .. } | Retirement::RefusedNoInflight { .. }
            )
        {
            return None;
        }
        // evaluate() checks whole batches, fragment counts, bounds and
        // the low eight bits of a gate fault's index. Use the full counters
        // here, since the fault index alone wraps after iteration 255.
        let completed_ops = second
            .completed_ops
            .checked_sub(self.before.completed_ops)?;
        let issued_chunks = second
            .issued_chunks
            .checked_sub(self.before.issued_chunks)?;
        let repeats = completed_ops / self.batch;
        (self.expected_receipt(repeats)? == raw).then_some(RingReceipt {
            status,
            repeats,
            completed_ops,
            issued_chunks,
        })
    }

    /// Two-SOB physical retirement check for a receipt-ordered reduction flight:
    /// requires `comp_sob == 1` (`DMA_CORE WRCOMP=1`) AND `clear_sob == 1`
    /// (`WREG_32(0xB810, 0, MB|EB) + MSG_LONG(MB|EB)`) for clean retirement,
    /// or BOTH `0` for pre-issue refusal. Never retires on missing clear receipt,
    /// overshoot, or dirty initial SOBs.
    pub fn confirm_reduce_receipt(
        &self,
        first: &Ctrl,
        comp_sob: u32,
        comp_raw: u32,
        clear_sob: u32,
        clear_raw: u32,
        second: &Ctrl,
    ) -> Option<RingReceipt> {
        let want_clear = self.clear_sob?;
        let status = self.confirm(first, second);
        if comp_sob != self.completion || clear_sob != want_clear {
            return None;
        }
        let completed_ops = second
            .completed_ops
            .checked_sub(self.before.completed_ops)?;
        let issued_chunks = second
            .issued_chunks
            .checked_sub(self.before.issued_chunks)?;
        match status {
            Retirement::RetiredClean { .. } => {
                (completed_ops == 1 && issued_chunks == 1 && comp_raw == 1 && clear_raw == 1)
                    .then_some(RingReceipt {
                        status,
                        repeats: 1,
                        completed_ops,
                        issued_chunks,
                    })
            }
            Retirement::RefusedNoInflight { .. } => {
                (completed_ops == 0 && issued_chunks == 0 && comp_raw == 0 && clear_raw == 0)
                    .then_some(RingReceipt {
                        status,
                        repeats: 0,
                        completed_ops,
                        issued_chunks,
                    })
            }
            Retirement::InProgress | Retirement::UnsafeKeepPinned { .. } => None,
        }
    }

    pub const fn clear_sob(&self) -> Option<u32> {
        self.clear_sob
    }

    fn evaluate(&self, c: &Ctrl) -> Retirement {
        let b = &self.before;
        let ready_ok = if b.caps == pdma::TX_REDUCE_RECEIPT_CAPS {
            c.is_ready_for_tx_reduce_receipt()
        } else {
            c.is_ready_for(self.role)
        };
        if c.magic != MAGIC
            || c.abi != ABI
            || c.caps != b.caps
            || c.arc != self.role.arc_id()
            || c.role != self.role as u32
            || c.seq != self.seq
            || c.mode != MODE_RING
            || c.ring_addr != self.ring_addr
            || c.ring_bytes != RING_BYTES as u32
            || c.has_trap()
            || c.reserved != [0; 4]
            || c.queue_count != b.queue_count
            || c.queue_cmds != b.queue_cmds
            || c.credit_returns != b.credit_returns
            || c.default_chunk != self.default_chunk
        {
            return Self::pinned(c);
        }
        let Some(ops) = c.completed_ops.checked_sub(b.completed_ops) else {
            return Self::pinned(c);
        };
        let Some(chunks) = c.issued_chunks.checked_sub(b.issued_chunks) else {
            return Self::pinned(c);
        };
        if ops > self.max_ops || chunks > self.max_chunks {
            return Self::pinned(c);
        }
        if c.ack == b.ack && ready_ok {
            return Retirement::InProgress;
        }
        if ops % self.batch != 0
            || (ops / self.batch).checked_mul(self.fragments) != Some(chunks)
            || if ops > 0 {
                c.last_bytes != self.last_bytes || c.last_source != self.last_source
            } else {
                c.last_bytes != b.last_bytes || c.last_source != b.last_source
            }
        {
            return Self::pinned(c);
        }
        if c.ack == self.seq
            && ready_ok
            && (self.gated || ops == self.max_ops)
            && c.last_sob == self.completion
        {
            return Retirement::RetiredClean {
                completed_ops: ops,
                issued_chunks: chunks,
            };
        }
        if c.state != STATE_FAULT || c.ack != b.ack || c.fault_detail & 0xffff != c.fault {
            return Self::pinned(c);
        }
        let stage = c.fault_detail >> 24;
        let pre_issue = matches!(
            (stage, c.fault),
            (pdma::STAGE_CTRL, FAULT_BAD_CTRL)
                | (
                    pdma::STAGE_RING_PREFLIGHT,
                    FAULT_BAD_RING | FAULT_BAD_DIRECTION | FAULT_BAD_ADDR | FAULT_BAD_WATCHDOG
                )
                | (pdma::STAGE_RING_EXEC, FAULT_BAD_SOB_INIT)
        ) || (self.clear_sob.is_some()
            && stage == pdma::STAGE_RING_PREFLIGHT
            && c.fault == pdma::FAULT_UNSUPPORTED_REDUCT);
        let gate_boundary = self.gated
            && ops < self.max_ops
            && stage == pdma::STAGE_RING_EXEC
            && match c.fault {
                // The timeout path also reports a concurrent sequence
                // change. Such a sample cannot retire this generation.
                FAULT_GATE_TIMEOUT => c.fault_aux == self.seq,
                pdma::FAULT_BAD_GATE => {
                    let step = ops / self.batch;
                    c.fault_aux != step
                        && c.fault_aux != step + 1
                        && c.fault_aux != pdma::GATE_CANCEL_TICKET
                }
                _ => false,
            }
            && (c.fault_detail >> 16) & 255 == (ops / self.batch) & 255
            && c.last_sob == self.completion;
        if (ops == 0 && pre_issue && c.last_sob == b.last_sob) || gate_boundary {
            return Retirement::RefusedNoInflight {
                fault: c.fault,
                detail: c.fault_detail,
                aux: c.fault_aux,
            };
        }
        Self::pinned(c)
    }
}

/// Offline verification result for a packed Stage-5 PDMA `.bin` image.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackedImageAudit {
    pub role: Role,
    pub total_bytes: usize,
    pub magic: u32,
    pub abi: u32,
    pub caps: u32,
    pub ctrl_offset: u32,
    pub reset_vector: u32,
    pub trap_vector: u32,
}

/// Inspect a packed Stage-5 PDMA engine binary (`.bin`, 294,956 bytes) offline:
/// verifies the Engine ARC header, zero-initialized DCCM segment, IVT vectors,
/// and `.g2cf_tag` (`0x40000080`, file offset `0x802c + 0x80`) matching `role`.
pub fn audit_packed_image(bin: &[u8], expected_role: Role) -> Result<PackedImageAudit, String> {
    audit_profile(bin, expected_role, expected_role.caps())
}

/// Inspect the opt-in stock Q0 profile. This cannot accept the experimental
/// queue firmware. The live owner independently pins the whole image.
pub fn audit_stock_queue_image(bin: &[u8], role: Role) -> Result<PackedImageAudit, String> {
    audit_profile(bin, role, role.stock_caps())
}

/// Require the separate GPQ2 RX tag. Digest selection is the owner's job.
pub fn audit_device_queue_image(bin: &[u8]) -> Result<PackedImageAudit, String> {
    audit_profile(bin, Role::Rx, pdma::DEVICE_RX_CAPS)
}

/// Inspect the opt-in receipt-ordered TX H2D FP32 ADD image (`caps = 0x11FE`).
/// Requires the complete capability mask of the separate TX image.
pub fn audit_tx_reduce_receipt_image(bin: &[u8]) -> Result<PackedImageAudit, String> {
    audit_profile(bin, Role::Tx, pdma::TX_REDUCE_RECEIPT_CAPS)
}

fn audit_profile(
    bin: &[u8],
    expected_role: Role,
    expected_caps: u32,
) -> Result<PackedImageAudit, String> {
    let hdr = ArcContainerHeader::parse(bin).map_err(|e| format!("header parse failed: {e}"))?;
    if hdr.kind != ArcImageKind::Engine {
        return Err(format!("expected Engine ARC binary, got {:?}", hdr.kind));
    }
    if hdr != ArcContainerHeader::new(ArcImageKind::Engine, 0x8000, 0x40000) || bin.len() != 0x4802c
    {
        return Err("unexpected PDMA section layout or image length".into());
    }
    let dccm_off = hdr.dccm_offset as usize;
    let dccm_end = dccm_off + hdr.dccm_size as usize;
    if bin.len() < dccm_end || bin[dccm_off..dccm_end].iter().any(|&b| b != 0) {
        return Err("DCCM segment must be all zero (no initialized PROGBITS in DCCM)".into());
    }
    let hbm_off = hdr.hbm_offset as usize;
    let hbm_end = hbm_off + hdr.hbm_size as usize;
    if bin.len() < hbm_end {
        return Err("truncated HBM segment".into());
    }
    let hbm = &bin[hbm_off..hbm_end];
    let reset_vector = g2cf_proto::read_u32_le(hbm, 0);
    let trap_vector = g2cf_proto::read_u32_le(hbm, 4);
    if hbm[0x38000..0x3802c] != bin[..0x2c] {
        return Err("invalid PDMA mirrored header".into());
    }
    if reset_vector != 0x4000_0100
        || trap_vector & 1 != 0
        || !(0x4000_0102..0x4003_8000).contains(&trap_vector)
    {
        return Err(format!(
            "unexpected IVT vectors: reset={reset_vector:#x}, trap={trap_vector:#x}"
        ));
    }

    let tag_off = 0x80usize;
    let magic = g2cf_proto::read_u32_le(hbm, tag_off);
    let abi = g2cf_proto::read_u32_le(hbm, tag_off + 4);
    let caps = g2cf_proto::read_u32_le(hbm, tag_off + 8);
    let ctrl_offset = g2cf_proto::read_u32_le(hbm, tag_off + 12);

    if magic != MAGIC {
        return Err(format!("bad tag magic {magic:#x}, expected {MAGIC:#x}"));
    }
    if abi != ABI {
        return Err(format!("bad tag abi {abi}, expected {ABI}"));
    }
    if caps != expected_caps {
        return Err(format!(
            "bad tag caps {caps:#x} for {:?}, expected {:#x}",
            expected_role, expected_caps
        ));
    }
    if ctrl_offset != CTRL_OFFSET {
        return Err(format!(
            "bad ctrl offset {ctrl_offset:#x}, expected {CTRL_OFFSET:#x}"
        ));
    }

    Ok(PackedImageAudit {
        role: expected_role,
        total_bytes: bin.len(),
        magic,
        abi,
        caps,
        ctrl_offset,
        reset_vector,
        trap_vector,
    })
}

/// Build and preflight-check an evidenced DCCM queue batch command for `role` and `queue_idx`.
#[allow(clippy::too_many_arguments)]
pub fn build_checked_queue_batch(
    role: Role,
    queue_idx: u32,
    fragmented: bool,
    dir: Direction,
    stream_tag: u8,
    api_id: u8,
    memset: bool,
    pay_addr: u32,
    pay_data: u32,
    watchdog_cg: Option<u8>,
    transfers: &[QueueTransfer],
) -> Result<Vec<u32>, ValidationError> {
    let group = role
        .expected_group_for_queue(queue_idx)
        .ok_or(ValidationError::BadQueuePkt)?;
    let opcode = if fragmented {
        pdma::CMD_BATCH_WITH_FRAG
    } else {
        pdma::CMD_BATCH_NO_FRAG
    };
    let batch = QueueBatch::build(
        opcode,
        group,
        dir,
        stream_tag,
        api_id,
        memset,
        pay_addr,
        pay_data,
        watchdog_cg,
        transfers,
    )?;
    batch.validate(role, queue_idx)?;
    let mut words = vec![0u32; batch.word_len()];
    batch
        .encode_words(&mut words)
        .map_err(|_| ValidationError::BadQueuePkt)?;
    Ok(words)
}

#[cfg(test)]
mod tests {
    use super::*;
    use g2cf_proto::topology::ArcCore;

    #[test]
    fn placement_matches_topology_and_scal_routing() {
        assert_eq!(
            ArcCore::new(PDMA_RX_PLACEMENT.arc_cpu_id).unwrap().dccm(),
            PDMA_RX_PLACEMENT.dccm_addr
        );
        assert_eq!(
            ArcCore::new(PDMA_TX_PLACEMENT.arc_cpu_id).unwrap().dccm(),
            PDMA_TX_PLACEMENT.dccm_addr
        );
        assert_eq!(PDMA_RX_PLACEMENT.queues.len(), 2);
        assert_eq!(PDMA_TX_PLACEMENT.queues.len(), 3);
        for s in COMPUTE_STREAM_ROUTING {
            let p = placement(s.role);
            let q = p.queues.iter().find(|q| q.index == s.queue_index).unwrap();
            assert_eq!(q.group_id, s.group_id);
            assert!(s.role.allows_direction(s.direction));
        }
    }

    #[test]
    fn override_jsons_have_required_test_guards() {
        for (json, has_rx, has_tx) in [
            (OVERRIDE_BOTH_JSON, true, true),
            (OVERRIDE_RX_JSON, true, false),
            (OVERRIDE_TX_JSON, false, true),
        ] {
            assert!(json.contains("\"op\":\"test\""));
            assert!(json.contains("g2cf_sos"));
            assert_eq!(json.contains("eng_g2cf_pdma_rx"), has_rx);
            assert_eq!(json.contains("eng_g2cf_pdma_tx"), has_tx);
            if has_rx {
                assert!(json.contains("/gaudi2/cores/engine_clusters/4/binary_name"));
                assert!(json.contains("\"value\":[\"PDMA_0\"]"));
            }
            if has_tx {
                assert!(json.contains("/gaudi2/cores/engine_clusters/5/binary_name"));
                assert!(json.contains("\"value\":[\"PDMA_1\"]"));
            }
        }
    }

    #[test]
    fn gated_receipt_requires_the_whole_prefix_even_when_fault_index_wraps() {
        let role = Role::Tx;
        let sob = 2 * 8192 + 519;
        let before = Ctrl {
            magic: MAGIC,
            abi: ABI,
            caps: role.caps(),
            state: pdma::STATE_READY,
            arc: role.arc_id(),
            role: role as u32,
            queue_count: role.max_queues(),
            mode: MODE_RING,
            seq: 4,
            ack: 4,
            ring_addr: 0x9000_1000,
            ring_bytes: RING_BYTES as u32,
            issued_chunks: 11,
            completed_ops: 7,
            last_sob: sob - 2,
            last_bytes: 128,
            last_source: 0x101,
            ..Ctrl::default()
        };
        let first = Desc {
            src: 0xfff0_8000_0000_0000,
            dst: 0x1001_6000_0000_0000,
            bytes: 8192,
            flags: Desc::make_flags(Direction::Host2Dev, false, false, 0),
            sob,
            delta: 1,
        };
        let ring = RingBuilder::new(role, 5)
            .host_window(first.src, 0x10000, 128)
            .hbm_window(first.dst, 0x10000, 128)
            .chunk_bytes(4096)
            .initial_sob(9)
            .gate_sob(sob - 1)
            .repeat(1024)
            .push(first)
            .unwrap()
            .push(Desc {
                src: first.src + 8192,
                dst: first.dst + 8192,
                delta: 2,
                flags: Desc::make_flags(Direction::Host2Dev, false, true, 0),
                ..first
            })
            .unwrap()
            .build()
            .unwrap();
        let flight = RingFlight::from_submission(role, &before, &ring, before.ring_addr).unwrap();
        let running = Ctrl { seq: 5, ..before };
        assert_eq!(flight.expected_receipt(1025), None);
        assert_eq!(flight.confirm_receipt(&running, sob, 9, &running), None);
        let refused = Ctrl {
            state: STATE_FAULT,
            fault: FAULT_BAD_RING,
            fault_detail: (pdma::STAGE_RING_PREFLIGHT << 24) | FAULT_BAD_RING,
            ..running
        };
        assert_eq!(
            flight
                .confirm_receipt(&refused, sob, 9, &refused)
                .unwrap()
                .repeats,
            0
        );
        assert_eq!(flight.confirm_receipt(&refused, sob, 0, &refused), None);
        for k in [0, 1, 255, 256, 257, 1023, 1024] {
            let clean = Ctrl {
                ack: 5,
                completed_ops: before.completed_ops + 2 * k,
                issued_chunks: before.issued_chunks + 3 * k,
                last_sob: sob,
                last_source: if k == 0 { before.last_source } else { 0x1_0101 },
                last_bytes: if k == 0 { before.last_bytes } else { 8192 },
                ..running
            };
            let raw = 9 + 3 * k;
            let stopped = Ctrl {
                state: STATE_FAULT,
                ack: 4,
                fault: FAULT_GATE_TIMEOUT,
                fault_aux: 5,
                fault_detail: (pdma::STAGE_RING_EXEC << 24)
                    | ((k & 255) << 16)
                    | FAULT_GATE_TIMEOUT,
                ..clean
            };
            for terminal in [clean, stopped] {
                let second = Ctrl {
                    heartbeat: 71,
                    ..terminal
                };
                let proof = flight.confirm_receipt(&terminal, sob, raw, &second);
                if k == 1024 && terminal == stopped {
                    assert!(proof.is_none());
                    continue;
                }
                let receipt = proof.unwrap();
                assert_eq!(
                    (
                        receipt.repeats,
                        receipt.completed_ops,
                        receipt.issued_chunks
                    ),
                    (k, 2 * k, 3 * k)
                );
                assert_eq!(
                    matches!(receipt.status, Retirement::RefusedNoInflight { .. }),
                    terminal == stopped
                );
                for wrong in [raw - 1, raw + 1, raw | 0x8000_0000, raw + 3 * 256] {
                    assert_eq!(flight.confirm_receipt(&terminal, sob, wrong, &second), None);
                }
                assert_eq!(
                    flight.confirm_receipt(&terminal, sob - 1, raw, &second),
                    None
                );
                let torn = Ctrl {
                    issued_chunks: second.issued_chunks + 1,
                    ..second
                };
                assert_eq!(flight.confirm_receipt(&terminal, sob, raw, &torn), None);
                assert_eq!(flight.confirm_receipt(&torn, sob, raw, &torn), None);
            }
        }
    }

    #[test]
    fn conservative_flight_tracker_refuses_unsafe_states() {
        let ready = Ctrl {
            magic: MAGIC,
            abi: ABI,
            caps: Role::Tx.caps(),
            state: pdma::STATE_READY,
            fault: pdma::FAULT_NONE,
            arc: Role::Tx.arc_id(),
            role: Role::Tx as u32,
            queue_count: 3,
            ..Ctrl::default()
        };
        let sob = 2 * 8192 + 512;
        let ring = RingBuilder::new(Role::Tx, 1)
            .hbm_window(0x1001_6000_0000_0000, 0x10000, 128)
            .host_window(0xFFF0_8000_0000_0000, 0x10000, 128)
            .chunk_bytes(4096)
            .push(Desc {
                src: 0xFFF0_8000_0000_0000,
                dst: 0x1001_6000_0000_0000,
                bytes: 8192,
                flags: Desc::make_flags(Direction::Host2Dev, false, false, 1),
                sob,
                delta: 1,
            })
            .unwrap()
            .build()
            .unwrap();
        let flight = RingFlight::from_submission(Role::Tx, &ready, &ring, 0x5000_1000).unwrap();

        // Still running.
        let running = Ctrl {
            seq: 1,
            mode: MODE_RING,
            ring_addr: 0x5000_1000,
            ring_bytes: RING_BYTES as u32,
            ..ready
        };
        assert_eq!(flight.evaluate(&running), Retirement::InProgress);
        for bad in [
            Ctrl {
                fault_detail: 1,
                ..running
            },
            Ctrl {
                fault_aux: 1,
                ..running
            },
            Ctrl {
                completed_ops: 2,
                ..running
            },
            Ctrl {
                issued_chunks: 3,
                ..running
            },
        ] {
            assert!(matches!(
                flight.confirm(&bad, &bad),
                Retirement::UnsafeKeepPinned { .. }
            ));
        }

        // Clean retirement after 2 chunks / 1 op.
        let clean = Ctrl {
            ack: 1,
            issued_chunks: 2,
            completed_ops: 1,
            last_sob: sob,
            last_source: 0x101,
            last_bytes: 8192,
            ..running
        };
        assert_eq!(
            flight.evaluate(&clean),
            Retirement::RetiredClean {
                completed_ops: 1,
                issued_chunks: 2,
            }
        );

        // An idle transition can retain counters from a previous queue
        // epoch. A new default chunk is independent of ring.chunk_bytes.
        let prior = Ctrl {
            seq: 6,
            ack: 6,
            queue_cmds: 12,
            issued_chunks: 31,
            completed_ops: 24,
            credit_returns: 1,
            ..ready
        };
        let next = pdma::Ring {
            seq: 7,
            end_seq: 7,
            ..ring
        };
        let cmd = ControlPublication::ring_submit(7, 0x5000_1000, 8192).unwrap();
        let handoff = RingFlight::from_publication(Role::Tx, &prior, &next, cmd).unwrap();
        let after = Ctrl {
            seq: 7,
            ack: 7,
            default_chunk: 8192,
            queue_cmds: 12,
            issued_chunks: 33,
            completed_ops: 25,
            credit_returns: 1,
            ..clean
        };
        assert_eq!(handoff.confirm(&after, &after), flight.evaluate(&clean));
        for bad in [
            Ctrl {
                default_chunk: 0,
                ..after
            },
            Ctrl {
                queue_cmds: 13,
                ..after
            },
            Ctrl {
                credit_returns: 2,
                ..after
            },
        ] {
            assert!(matches!(
                handoff.confirm(&bad, &bad),
                Retirement::UnsafeKeepPinned { .. }
            ));
        }
        for bad in [
            ControlPublication { seq: 6, ..cmd },
            ControlPublication {
                mode: MODE_STOCK_QUEUE,
                ..cmd
            },
            ControlPublication {
                ring_bytes: 0,
                ..cmd
            },
        ] {
            assert!(RingFlight::from_publication(Role::Tx, &prior, &next, bad).is_err());
        }

        // Preflight fault before any issue -> safe refusal.
        let refused = Ctrl {
            state: STATE_FAULT,
            fault: FAULT_BAD_ADDR,
            fault_detail: 0x0300_0011,
            ..running
        };
        assert_eq!(
            flight.evaluate(&refused),
            Retirement::RefusedNoInflight {
                fault: FAULT_BAD_ADDR,
                detail: 0x0300_0011,
                aux: 0,
            }
        );

        // Only the separate TX arithmetic image reports this ring fault.
        let wrong_image = Ctrl {
            fault: pdma::FAULT_UNSUPPORTED_REDUCT,
            fault_detail: (pdma::STAGE_RING_PREFLIGHT << 24) | pdma::FAULT_UNSUPPORTED_REDUCT,
            ..refused
        };
        assert!(matches!(
            flight.evaluate(&wrong_image),
            Retirement::UnsafeKeepPinned { .. }
        ));

        // Fault after 1 chunk was already issued -> MUST keep pinned!
        let mid_fault = Ctrl {
            state: STATE_FAULT,
            fault: pdma::FAULT_SOB_OVERSHOOT,
            issued_chunks: 1,
            ..running
        };
        assert!(matches!(
            flight.evaluate(&mid_fault),
            Retirement::UnsafeKeepPinned { .. }
        ));

        // Hardware trap -> MUST keep pinned!
        let trapped = Ctrl {
            state: STATE_FAULT,
            fault: pdma::FAULT_TRAP,
            ecr: 0x0004_0000,
            ..running
        };
        assert!(matches!(
            flight.evaluate(&trapped),
            Retirement::UnsafeKeepPinned { .. }
        ));
    }

    #[test]
    fn queue_encoder_rejects_wrong_direction_and_accepts_empty_sync() {
        let h2d = QueueTransfer::new(0xFFF0_8000_0000_0000, 0x1001_6000_0000_0000, 4096);
        let words = build_checked_queue_batch(
            Role::Tx,
            2,
            false,
            Direction::Host2Dev,
            0,
            1,
            false,
            0xFC50_0800,
            pdma::SOB_ADD_FLAG | 1,
            None,
            &[h2d],
        )
        .unwrap();
        assert_eq!(words.len(), 9);

        // RX refuses H2D.
        assert_eq!(
            build_checked_queue_batch(
                Role::Rx,
                0,
                true,
                Direction::Host2Dev,
                0,
                1,
                false,
                0xFC50_0800,
                pdma::SOB_ADD_FLAG | 1,
                None,
                &[h2d],
            ),
            Err(ValidationError::BadDirection)
        );

        // Synapse empty PDMA sync fence accepted on both RX and TX.
        let empty = QueueTransfer::new(0, 0, 0);
        let sync_words = build_checked_queue_batch(
            Role::Rx,
            0,
            false,
            Direction::Dev2Dev,
            0,
            0,
            true,
            0xFC50_0800,
            pdma::SOB_ADD_FLAG | 1,
            None,
            &[empty],
        )
        .unwrap();
        assert_eq!(sync_words.len(), 9);
    }
}
