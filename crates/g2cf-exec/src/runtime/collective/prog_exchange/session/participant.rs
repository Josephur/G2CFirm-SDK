// SPDX-License-Identifier: MIT OR Apache-2.0
//! Per-rank multi-process card-started exchange participant.
//!
//! Unlike [`ExchangeSession`], which owns all participating cards inside one
//! process, [`ExchangeParticipant`] owns exactly one card (`rank` of
//! `2..=8`) so multi-process runtimes can coordinate over their own IPC or
//! sockets:
//! 1. Each process opens its own [`DagSession`] via [`DagSession::open_exchange`]
//!    (or [`DagSession::open_exchange_for_scale`]).
//! 2. Each process calls [`ExchangeParticipant::attach`], receiving
//!    `(ExchangeParticipant, RankConnectInfo)`. Zero wire packets are sent.
//! 3. Processes exchange the fixed-size, CRC-32C-checked
//!    [`RankConnectInfo::to_bytes`] records over caller IPC and parse them with
//!    [`RankConnectInfo::from_bytes`].
//! 4. Each process calls [`ExchangeParticipant::connect`] to validate all peer
//!    records, transition its scale-up QPs to `RTS`, and bind its NIC ARCs.
//! 5. Processes build matching [`ExchangePlan`]s from the exchanged
//!    [`RankConnectInfo::memory`] records, register local slots, and execute
//!    exchanges (including staggered / non-lockstep `arm` + `submit_report`).

use super::*;
use crate::runtime::collective::{
    prog_exchange::transport::{LiveSingleRankFabric, port_is_halted},
    qprobe,
};
use g2cf_proto::network::{
    prog::crc32c_word,
    wtd::safe_sram_pool,
};

/// Wire magic for [`RankConnectInfo`] (`"G2RC"` in little-endian).
pub const RANK_CONNECT_INFO_MAGIC: u32 = 0x4352_3247;
/// Current binary serialization version for [`RankConnectInfo`].
pub const RANK_CONNECT_INFO_VERSION: u16 = 1;
/// Exact fixed byte length of a serialized [`RankConnectInfo`] record (`160` bytes).
pub const RANK_CONNECT_INFO_BYTES: usize = 160;

const FLAG_COMPACT: u16 = 1 << 0;
const FLAG_WIDE: u16 = 1 << 1;
const FLAG_QUALIFY_5_8: u16 = 1 << 2;
const FLAGS_KNOWN_MASK: u16 = FLAG_COMPACT | FLAG_WIDE | FLAG_QUALIFY_5_8;

/// Versioned, fixed-size, CRC-32C-protected per-rank connection descriptor
/// exchanged out-of-band between independent processes before
/// [`ExchangeParticipant::connect`].
///
/// Serializes deterministically in little-endian (`160` bytes) with zero extra
/// crate dependencies via [`Self::to_bytes`] and [`Self::from_bytes`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RankConnectInfo {
    version: u16,
    flags: u16,
    rank: u8,
    card_count: u8,
    module_id: u8,
    modules: [u8; HLS2_MODULES],
    hbm_va: u64,
    hbm_bytes: u32,
    sram_lo: u32,
    sram_bytes: u32,
    wq_size: u32,
    qpns: [[u32; 3]; HLS2_MODULES],
}

impl RankConnectInfo {
    /// Construct and validate a [`RankConnectInfo`] for one rank.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        modules: &[u8],
        rank: usize,
        compact: bool,
        wide: bool,
        scale: ExchangeScale,
        hbm_va: u64,
        hbm_bytes: u32,
        sram_lo: u32,
        sram_bytes: u32,
        wq_size: u32,
        qpns: [[u32; 3]; HLS2_MODULES],
    ) -> Result<Self> {
        let n = modules.len();
        if !(2..=HLS2_MODULES).contains(&n) || rank >= n {
            return Err(ExchangeError::BadCardCount { cards: n }.into());
        }
        let mut mod_arr = [0u8; HLS2_MODULES];
        mod_arr[..n].copy_from_slice(modules);
        let mut flags = 0u16;
        if compact {
            flags |= FLAG_COMPACT;
        }
        if wide {
            flags |= FLAG_WIDE;
        }
        if scale == ExchangeScale::QualifyFiveToEight {
            flags |= FLAG_QUALIFY_5_8;
        }
        let info = Self {
            version: RANK_CONNECT_INFO_VERSION,
            flags,
            rank: rank as u8,
            card_count: n as u8,
            module_id: modules[rank],
            modules: mod_arr,
            hbm_va,
            hbm_bytes,
            sram_lo,
            sram_bytes,
            wq_size,
            qpns,
        };
        info.validate()?;
        Ok(info)
    }

    /// Zero-based rank index within `modules()` (`0..card_count()`).
    pub const fn rank(&self) -> usize {
        self.rank as usize
    }

    /// Total participating cards (`2..=8`).
    pub const fn card_count(&self) -> usize {
        self.card_count as usize
    }

    /// Physical HLS2 module ID (`0..8`) owned by this rank.
    pub const fn module_id(&self) -> u8 {
        self.module_id
    }

    /// Ordered HLS2 module IDs for the whole group (`len == card_count()`).
    pub fn modules(&self) -> &[u8] {
        &self.modules[..self.card_count()]
    }

    /// Group scale reservation (`Standard` for `2..=4`, `QualifyFiveToEight` for `5..=8`).
    pub const fn scale(&self) -> ExchangeScale {
        if self.flags & FLAG_QUALIFY_5_8 != 0 {
            ExchangeScale::QualifyFiveToEight
        } else {
            ExchangeScale::Standard
        }
    }

    /// True if this rank opened with the Compact/Reports MME image.
    pub const fn is_compact(&self) -> bool {
        self.flags & FLAG_COMPACT != 0
    }

    /// True if this rank opened with the `224 MiB` wide `hbm_shared` override.
    pub const fn is_wide(&self) -> bool {
        self.flags & FLAG_WIDE != 0
    }

    /// Base 64-bit HBM VA of this rank's full NIC lease (including the 1 MiB prefix).
    pub const fn hbm_va(&self) -> u64 {
        self.hbm_va
    }

    /// Total byte length of this rank's full NIC lease (including the 1 MiB prefix).
    pub const fn hbm_bytes(&self) -> u32 {
        self.hbm_bytes
    }

    /// `(sram_lo, sram_bytes)` of this rank's usable SRAM pool.
    pub const fn sram_pool(&self) -> (u32, u32) {
        (self.sram_lo, self.sram_bytes)
    }

    /// Work-queue size configured on this rank's scale-up QPs.
    pub const fn wq_size(&self) -> u32 {
        self.wq_size
    }

    /// Local QP number created by this rank targeting `peer_rank` on `sub_nic` (`0..3`).
    pub fn qpn_for(&self, peer_rank: usize, sub_nic: u8) -> Result<u32> {
        if peer_rank >= self.card_count() || peer_rank == self.rank() || sub_nic >= 3 {
            return Err("invalid peer_rank or sub_nic for QPN lookup".into());
        }
        let qpn = self.qpns[peer_rank][usize::from(sub_nic)];
        if !(1..=65535).contains(&qpn) {
            return Err(format!("invalid QPN {qpn} for rank {} -> peer {peer_rank} sub {sub_nic}", self.rank).into());
        }
        Ok(qpn)
    }

    /// Reconstruct this rank's [`ExchangeMemory`] partition (`hbm`, `sram`,
    /// `dummy_tx`, `dummy_rx`) so all processes can build matching [`ExchangePlan`]s.
    pub fn memory(&self) -> Result<ExchangeMemory> {
        self.validate()?;
        let allocation = Arena::hbm(self.hbm_va, u64::from(self.hbm_bytes))?.backing();
        ExchangeMemory::offline_for_cards(allocation, self.card_count())
    }

    /// Strictly validate every field, topology invariant, memory guard, and QPN slot.
    pub fn validate(&self) -> Result<()> {
        if self.version != RANK_CONNECT_INFO_VERSION {
            return Err(format!(
                "unsupported RankConnectInfo version {} (expected {RANK_CONNECT_INFO_VERSION})",
                self.version
            )
            .into());
        }
        if self.flags & !FLAGS_KNOWN_MASK != 0 {
            return Err(format!("unknown RankConnectInfo flags {:#x}", self.flags).into());
        }
        let n = self.card_count as usize;
        if !(2..=HLS2_MODULES).contains(&n) {
            return Err(ExchangeError::BadCardCount { cards: n }.into());
        }
        let expect_5_8 = n >= 5;
        if self.is_qualify_5_8() != expect_5_8 {
            return Err("RankConnectInfo scale flag disagrees with card_count".into());
        }
        let rank = self.rank as usize;
        if rank >= n {
            return Err(format!("RankConnectInfo rank {rank} out of range 0..{n}").into());
        }
        let mut uniq = BTreeSet::new();
        for &m in &self.modules[..n] {
            if usize::from(m) >= HLS2_MODULES || !uniq.insert(m) {
                return Err(ExchangeError::BadModules.into());
            }
        }
        if self.modules[n..].iter().any(|&m| m != 0) {
            return Err("non-zero trailing module slot in RankConnectInfo".into());
        }
        if self.module_id != self.modules[rank] {
            return Err(format!(
                "RankConnectInfo module_id {} disagrees with modules[{rank}]={}",
                self.module_id, self.modules[rank]
            )
            .into());
        }
        let allocation = Arena::hbm(self.hbm_va, u64::from(self.hbm_bytes))?.backing();
        ExchangeMemory::offline_for_cards(allocation, n)?;
        if !safe_sram_pool(self.sram_lo, self.sram_bytes) {
            return Err("invalid SRAM pool in RankConnectInfo".into());
        }
        if self.wq_size != DEFAULT_WQ_SIZE {
            return Err(format!(
                "unsupported RankConnectInfo wq_size {} (expected {DEFAULT_WQ_SIZE})",
                self.wq_size
            )
            .into());
        }
        for (peer, peer_qpns) in self.qpns.iter().enumerate() {
            let active = peer < n && peer != rank;
            for (sub, &qpn) in peer_qpns.iter().enumerate() {
                if active {
                    if !(1..=65535).contains(&qpn) {
                        return Err(format!(
                            "invalid QPN {qpn} in RankConnectInfo rank {rank} -> peer {peer} sub {sub}"
                        )
                        .into());
                    }
                } else if qpn != 0 {
                    return Err(format!(
                        "non-zero inactive QPN {qpn} in RankConnectInfo rank {rank} slot {peer} sub {sub}"
                    )
                    .into());
                }
            }
        }
        Ok(())
    }

    const fn is_qualify_5_8(&self) -> bool {
        self.flags & FLAG_QUALIFY_5_8 != 0
    }

    /// Serialize to a fixed 160-byte little-endian wire buffer with trailing CRC-32C.
    pub fn to_bytes(&self) -> [u8; RANK_CONNECT_INFO_BYTES] {
        let mut out = [0u8; RANK_CONNECT_INFO_BYTES];
        out[0..4].copy_from_slice(&RANK_CONNECT_INFO_MAGIC.to_le_bytes());
        out[4..6].copy_from_slice(&self.version.to_le_bytes());
        out[6..8].copy_from_slice(&self.flags.to_le_bytes());
        out[8] = self.rank;
        out[9] = self.card_count;
        out[10] = self.module_id;
        out[11] = 0; // reserved0
        out[12..20].copy_from_slice(&self.modules);
        out[20..28].copy_from_slice(&self.hbm_va.to_le_bytes());
        out[28..32].copy_from_slice(&self.hbm_bytes.to_le_bytes());
        out[32..36].copy_from_slice(&self.sram_lo.to_le_bytes());
        out[36..40].copy_from_slice(&self.sram_bytes.to_le_bytes());
        out[40..44].copy_from_slice(&self.wq_size.to_le_bytes());
        let mut at = 44usize;
        for peer_qpns in &self.qpns {
            for &qpn in peer_qpns {
                out[at..at + 4].copy_from_slice(&qpn.to_le_bytes());
                at += 4;
            }
        }
        // bytes 140..156: reserved1 = [0u32; 4]
        let crc = crc32c_bytes(&out[..156]);
        out[156..160].copy_from_slice(&crc.to_le_bytes());
        out
    }

    /// Deserialize and strictly validate a 160-byte [`RankConnectInfo`] wire buffer.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        if bytes.len() != RANK_CONNECT_INFO_BYTES {
            return Err(format!(
                "RankConnectInfo length {} != {RANK_CONNECT_INFO_BYTES}",
                bytes.len()
            )
            .into());
        }
        let expected_crc = u32::from_le_bytes(bytes[156..160].try_into()?);
        let computed_crc = crc32c_bytes(&bytes[..156]);
        if expected_crc != computed_crc {
            return Err(format!(
                "RankConnectInfo CRC-32C mismatch: got {expected_crc:#010x}, computed {computed_crc:#010x}"
            )
            .into());
        }
        let magic = u32::from_le_bytes(bytes[0..4].try_into()?);
        if magic != RANK_CONNECT_INFO_MAGIC {
            return Err(format!(
                "RankConnectInfo magic mismatch: got {magic:#010x}, expected {RANK_CONNECT_INFO_MAGIC:#010x}"
            )
            .into());
        }
        let version = u16::from_le_bytes(bytes[4..6].try_into()?);
        let flags = u16::from_le_bytes(bytes[6..8].try_into()?);
        let rank = bytes[8];
        let card_count = bytes[9];
        let module_id = bytes[10];
        let reserved0 = bytes[11];
        if reserved0 != 0 || bytes[140..156].iter().any(|&b| b != 0) {
            return Err("non-zero reserved bytes in RankConnectInfo".into());
        }
        let mut modules = [0u8; HLS2_MODULES];
        modules.copy_from_slice(&bytes[12..20]);
        let hbm_va = u64::from_le_bytes(bytes[20..28].try_into()?);
        let hbm_bytes = u32::from_le_bytes(bytes[28..32].try_into()?);
        let sram_lo = u32::from_le_bytes(bytes[32..36].try_into()?);
        let sram_bytes = u32::from_le_bytes(bytes[36..40].try_into()?);
        let wq_size = u32::from_le_bytes(bytes[40..44].try_into()?);
        let mut qpns = [[0u32; 3]; HLS2_MODULES];
        let mut at = 44usize;
        for peer in &mut qpns {
            for slot in peer.iter_mut() {
                *slot = u32::from_le_bytes(bytes[at..at + 4].try_into()?);
                at += 4;
            }
        }
        let info = Self {
            version,
            flags,
            rank,
            card_count,
            module_id,
            modules,
            hbm_va,
            hbm_bytes,
            sram_lo,
            sram_bytes,
            wq_size,
            qpns,
        };
        info.validate()?;
        Ok(info)
    }
}

fn crc32c_bytes(data: &[u8]) -> u32 {
    debug_assert!(data.len().is_multiple_of(4));
    let mut crc = 0xffff_ffffu32;
    for chunk in data.chunks_exact(4) {
        let w = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        crc = crc32c_word(crc, w);
    }
    crc ^ 0xffff_ffff
}

/// Validate a caller-supplied peer list (either all `N` ranks including `local`,
/// or the `N - 1` remote ranks) and return the canonical rank-ordered `Vec` of
/// length `N`.
fn validate_peer_set(
    local: &RankConnectInfo,
    peers: &[RankConnectInfo],
) -> Result<Vec<RankConnectInfo>> {
    local.validate()?;
    let n = local.card_count();
    if peers.len() != n && peers.len() != n - 1 {
        return Err(format!(
            "expected {} (or {} including self) RankConnectInfo records, got {}",
            n - 1,
            n,
            peers.len()
        )
        .into());
    }
    let mut by_rank: Vec<Option<RankConnectInfo>> = vec![None; n];
    let mut seen_self = false;
    for &peer in peers {
        peer.validate()?;
        if peer.card_count != local.card_count
            || peer.modules != local.modules
            || peer.flags != local.flags
            || peer.wq_size != local.wq_size
        {
            return Err(format!(
                "peer rank {} configuration disagrees with local rank {}",
                peer.rank, local.rank
            )
            .into());
        }
        let r = peer.rank();
        if r == local.rank() {
            if seen_self {
                return Err(format!("duplicate RankConnectInfo for local rank {r}").into());
            }
            if peer != *local {
                return Err(format!(
                    "RankConnectInfo for local rank {r} disagrees with attached card"
                )
                .into());
            }
            seen_self = true;
            by_rank[r] = Some(peer);
        } else {
            if by_rank[r].is_some() {
                return Err(format!("duplicate RankConnectInfo for peer rank {r}").into());
            }
            by_rank[r] = Some(peer);
        }
    }
    by_rank[local.rank()] = Some(*local);
    let mut out = Vec::with_capacity(n);
    for (r, slot) in by_rank.into_iter().enumerate() {
        out.push(slot.ok_or_else(|| format!("missing RankConnectInfo for rank {r}"))?);
    }
    Ok(out)
}

// ---------- Single-rank fabric abstraction (shared by live & offline simulation) ----------

trait ParticipantFabric {
    type Queue;
    type Baseline;
    type SpanState;

    fn hbm_va(&self) -> u64;
    fn hbm_bytes(&self) -> u32;
    fn shared_device_va(&self) -> u64;
    fn shared_core_addr(&self) -> u32;
    fn shared_bytes(&self) -> u64;
    fn sram_pool(&self) -> (u32, u32);
    fn local_qpn(&self, dst: usize, sub: u8) -> Result<u32>;
    fn connect_peers(
        &mut self,
        topology: &ProgExchangePlan,
        rank: usize,
        peers: &[RankConnectInfo],
    ) -> Result<()>;

    fn read_ctrl(&self, hw_port: u8) -> Result<n::Ctrl>;
    fn read_ctrl_status(&self, hw_port: u8) -> Result<(u32, u32)>;
    fn read_prog_ctrl(&self, hw_port: u8) -> Result<ProgCtrl>;
    fn read_prog_idle_snapshot(&self, hw_port: u8) -> Result<(u32, u32, u32, u64)>;
    fn read_prog_run_status(&self, hw_port: u8) -> Result<(u32, u32)>;
    fn read_prog_armed_status(&self, hw_port: u8) -> Result<(u32, u32, u32, u32)>;
    fn read_prog_done_status(&self, hw_port: u8) -> Result<(u32, u32)>;
    fn read_prog_completion_counts(&self, hw_port: u8) -> Result<(u32, u64)>;
    fn read_prog_dir_entry(&self, hw_port: u8, prog_id: u32) -> Result<ProgDirEntry>;
    fn read_prog_dir_header(&self, hw_port: u8, prog_id: u32) -> Result<(u32, u32)>;
    fn read_prog_markers(&self, hw_port: u8) -> Result<[u32; 8]>;
    fn write_owner(&mut self, hw_port: u8, owner: n::Owner) -> Result<()>;
    fn write_wtd_lease(&mut self, hw_port: u8, lease: WtdLease) -> Result<()>;
    fn write_mode(&mut self, hw_port: u8, mode: u32) -> Result<()>;
    fn publish_bind(&mut self, hw_port: u8, cookie: u32) -> Result<()>;
    fn write_prog_cmd(&mut self, hw_port: u8, cmd: ProgCmd) -> Result<()>;
    fn publish_prog_arm(&mut self, hw_port: u8, seq: u32) -> Result<()>;

    fn read_sob(&self, idx: u32) -> Result<u32>;
    fn write_sob(&mut self, idx: u32, raw_val: u32) -> Result<()>;
    fn clear_sob(&mut self, idx: u32) -> Result<()>;
    fn clear_all_sobs(&mut self) -> Result<()>;
    fn read_mon_status(&self, mon_idx: u32) -> Result<u32>;
    fn configure_monitor_unarmed(&mut self, cfg: MonitorArmConfig) -> Result<u32>;
    fn retire_nic_monitors_only(&mut self) -> Result<usize>;
    fn retire_armed_monitors(&mut self) -> Result<usize>;
    fn audit_pool_monitors_idle(&self) -> Result<Vec<u32>>;
    fn upload_internal(&mut self, dst_va: u64, data: &[u8]) -> Result<()>;

    fn prepare_compute(
        &mut self,
        image: &ExchangeImage,
        span_timestamps: bool,
    ) -> Result<PreparedCompute<Self::Queue, Self::Baseline, Self::SpanState>>;
    fn queue_pending(queue: &Self::Queue) -> bool;
    fn submit_compute(
        &mut self,
        queue: &mut Self::Queue,
        active: &mut Option<u64>,
    ) -> Result<bool>;
    fn wait_compute_cg(&mut self, target: u64, timeout: Duration) -> Result<bool>;
    fn drain_compute_cg(&mut self, target: u64, timeout: Duration) -> Result<bool>;
    fn verify_compute(
        &mut self,
        target: u64,
        image: &ExchangeImage,
        baseline: &Self::Baseline,
    ) -> Result<()>;
    fn clear_compute(&self, image: &ExchangeImage) -> Result<()>;
    fn queue_stats(queue: &Self::Queue) -> ExchangeQueueStats;
    fn read_device_span(&mut self, state: Self::SpanState) -> Result<(u64, (u32, u32))>;
    fn card_healthy(&self) -> bool;

    fn destroy_all_qps(&mut self);
    fn qps_closed_cleanly(&self) -> bool;
    fn check_async_errors(&self) -> Result<()>;
    fn check_stop(&self) -> Result<()>;
    fn poll_progress(&mut self) -> Result<()> {
        Ok(())
    }
    fn teardown_quiet(&self) -> Duration {
        TEARDOWN_QUIET
    }
    fn release_replaced_image(&mut self, _image: ExchangeImage) -> Result<()> {
        Ok(())
    }
}

impl ParticipantFabric for LiveSingleRankFabric {
    type Queue = ExchangeQueue;
    type Baseline = Option<[g2cf_proto::mme_indirect::G2cfMmeCtrlV1; 2]>;
    type SpanState = (Dag, crate::scal::TimeSync);

    fn hbm_va(&self) -> u64 {
        LiveSingleRankFabric::hbm_va(self)
    }
    fn hbm_bytes(&self) -> u32 {
        LiveSingleRankFabric::hbm_bytes(self)
    }
    fn shared_device_va(&self) -> u64 {
        LiveSingleRankFabric::shared_device_va(self)
    }
    fn shared_core_addr(&self) -> u32 {
        LiveSingleRankFabric::shared_core_addr(self)
    }
    fn shared_bytes(&self) -> u64 {
        LiveSingleRankFabric::shared_bytes(self)
    }
    fn sram_pool(&self) -> (u32, u32) {
        LiveSingleRankFabric::sram_pool(self)
    }
    fn local_qpn(&self, dst: usize, sub: u8) -> Result<u32> {
        LiveSingleRankFabric::local_qpn(self, dst, sub)
    }
    fn connect_peers(
        &mut self,
        topology: &ProgExchangePlan,
        rank: usize,
        peers: &[RankConnectInfo],
    ) -> Result<()> {
        LiveSingleRankFabric::connect_peers(self, topology, rank, peers)
    }

    fn read_ctrl(&self, hw_port: u8) -> Result<n::Ctrl> {
        Ok(self.dccm(hw_port)?.read_ctrl())
    }
    fn read_ctrl_status(&self, hw_port: u8) -> Result<(u32, u32)> {
        Ok(self.dccm(hw_port)?.read_ctrl_status())
    }
    fn read_prog_ctrl(&self, hw_port: u8) -> Result<ProgCtrl> {
        Ok(self.dccm(hw_port)?.read_prog_ctrl())
    }
    fn read_prog_idle_snapshot(&self, hw_port: u8) -> Result<(u32, u32, u32, u64)> {
        Ok(self.dccm(hw_port)?.read_prog_idle_snapshot())
    }
    fn read_prog_run_status(&self, hw_port: u8) -> Result<(u32, u32)> {
        Ok(self.dccm(hw_port)?.read_prog_run_status())
    }
    fn read_prog_armed_status(&self, hw_port: u8) -> Result<(u32, u32, u32, u32)> {
        Ok(self.dccm(hw_port)?.read_prog_armed_status())
    }
    fn read_prog_done_status(&self, hw_port: u8) -> Result<(u32, u32)> {
        Ok(self.dccm(hw_port)?.read_prog_done_status())
    }
    fn read_prog_completion_counts(&self, hw_port: u8) -> Result<(u32, u64)> {
        Ok(self.dccm(hw_port)?.read_prog_completion_counts())
    }
    fn read_prog_dir_entry(&self, hw_port: u8, prog_id: u32) -> Result<ProgDirEntry> {
        Ok(self.dccm(hw_port)?.read_prog_dir_entry(prog_id))
    }
    fn read_prog_dir_header(&self, hw_port: u8, prog_id: u32) -> Result<(u32, u32)> {
        Ok(self.dccm(hw_port)?.read_prog_dir_header(prog_id))
    }
    fn read_prog_markers(&self, hw_port: u8) -> Result<[u32; 8]> {
        Ok(self.dccm(hw_port)?.read_prog_markers())
    }
    fn write_owner(&mut self, hw_port: u8, owner: n::Owner) -> Result<()> {
        self.dccm(hw_port)?.write_owner(owner);
        Ok(())
    }
    fn write_wtd_lease(&mut self, hw_port: u8, lease: WtdLease) -> Result<()> {
        self.dccm(hw_port)?.write_wtd_lease(lease);
        Ok(())
    }
    fn write_mode(&mut self, hw_port: u8, mode: u32) -> Result<()> {
        self.dccm(hw_port)?.write_mode(mode);
        Ok(())
    }
    fn publish_bind(&mut self, hw_port: u8, cookie: u32) -> Result<()> {
        self.dccm(hw_port)?.publish_bind(cookie);
        Ok(())
    }
    fn write_prog_cmd(&mut self, hw_port: u8, cmd: ProgCmd) -> Result<()> {
        self.dccm(hw_port)?.write_prog_cmd(cmd);
        Ok(())
    }
    fn publish_prog_arm(&mut self, hw_port: u8, seq: u32) -> Result<()> {
        self.dccm(hw_port)?.publish_prog_arm(seq);
        Ok(())
    }

    fn read_sob(&self, idx: u32) -> Result<u32> {
        self.sm2()?.read_sob(idx)
    }
    fn write_sob(&mut self, idx: u32, raw_val: u32) -> Result<()> {
        self.sm2_mut()?.write_sob(idx, raw_val)
    }
    fn clear_sob(&mut self, idx: u32) -> Result<()> {
        self.sm2_mut()?.clear_sob(idx)
    }
    fn clear_all_sobs(&mut self) -> Result<()> {
        self.sm2_mut()?.clear_all_sobs()
    }
    fn read_mon_status(&self, mon_idx: u32) -> Result<u32> {
        self.sm2()?.read_mon_status(mon_idx)
    }
    fn configure_monitor_unarmed(&mut self, cfg: MonitorArmConfig) -> Result<u32> {
        self.sm2_mut()?.configure_monitor_unarmed(cfg)
    }
    fn retire_nic_monitors_only(&mut self) -> Result<usize> {
        self.sm2_mut()?.retire_nic_monitors_only()
    }
    fn retire_armed_monitors(&mut self) -> Result<usize> {
        self.sm2_mut()?.retire_armed_monitors()
    }
    fn audit_pool_monitors_idle(&self) -> Result<Vec<u32>> {
        self.sm2()?.audit_pool_monitors_idle()
    }
    fn upload_internal(&mut self, dst_va: u64, data: &[u8]) -> Result<()> {
        self.upload(dst_va, data)
    }

    fn prepare_compute(
        &mut self,
        image: &ExchangeImage,
        span_timestamps: bool,
    ) -> Result<PreparedCompute<Self::Queue, Self::Baseline, Self::SpanState>> {
        let dag = self.dag_mut()?;
        if span_timestamps {
            let (marked, before) = dag.stage_exchange_span_markers(image.graph())?;
            let (queue, baseline) = dag.exchange_queue(image, Some(&marked))?;
            Ok(PreparedCompute {
                queue,
                baseline,
                span: Some((marked, before)),
            })
        } else {
            let (queue, baseline) = dag.exchange_queue(image, None)?;
            Ok(PreparedCompute {
                queue,
                baseline,
                span: None,
            })
        }
    }

    fn queue_pending(queue: &Self::Queue) -> bool {
        queue.pending()
    }

    fn submit_compute(
        &mut self,
        queue: &mut Self::Queue,
        active: &mut Option<u64>,
    ) -> Result<bool> {
        self.dag_mut()?.submit_exchange(queue, active)
    }

    fn wait_compute_cg(&mut self, target: u64, timeout: Duration) -> Result<bool> {
        self.dag_mut()?.poll_exchange(target, timeout, false)
    }

    fn drain_compute_cg(&mut self, target: u64, timeout: Duration) -> Result<bool> {
        self.dag_mut()?.poll_exchange(target, timeout, true)
    }

    fn verify_compute(
        &mut self,
        target: u64,
        image: &ExchangeImage,
        baseline: &Self::Baseline,
    ) -> Result<()> {
        self.dag_mut()?
            .verify_exchange(target, image.graph(), *baseline)
    }

    fn clear_compute(&self, image: &ExchangeImage) -> Result<()> {
        self.dag()?.clear_exchange_compute(image.graph())
    }

    fn queue_stats(queue: &Self::Queue) -> ExchangeQueueStats {
        let (submissions, empty_refills, peak_credits, peak_ring_bytes) = queue.stats();
        ExchangeQueueStats {
            submissions,
            empty_refills,
            peak_credits,
            peak_ring_bytes,
        }
    }

    fn read_device_span(&mut self, (marked, before): Self::SpanState) -> Result<(u64, (u32, u32))> {
        self.dag_mut()?.read_exchange_span_markers(&marked, &before)
    }

    fn card_healthy(&self) -> bool {
        self.dag().and_then(|d| d.exchange_info()).is_ok()
    }

    fn destroy_all_qps(&mut self) {
        LiveSingleRankFabric::destroy_all_qps(self);
    }

    fn qps_closed_cleanly(&self) -> bool {
        LiveSingleRankFabric::qps_closed_cleanly(self)
    }

    fn check_async_errors(&self) -> Result<()> {
        LiveSingleRankFabric::check_async_errors(self)
    }

    fn check_stop(&self) -> Result<()> {
        check_not_stopped()
    }

    fn release_replaced_image(&mut self, image: ExchangeImage) -> Result<()> {
        if let ExchangeImage::Resident(p) = image {
            self.dag_mut()?.release(*p)?;
        }
        Ok(())
    }
}

// ---------- Per-rank state machine (shared between live and offline tests) ----------

struct RankProgram {
    card: CardProgram,
    ports: Vec<PortProgram>,
    expected_triggers: [u32; 9],
    /// Maximum early arrivals that faster peers may legally deposit on `arr[0]`
    /// (and `arr[1]` for 2-in-flight schedules) before this rank calls `arm()`.
    early_arr_caps: [u32; 2],
    dir_verified: bool,
}

struct RankArmed<Q, B, S> {
    slot: usize,
    queue: Q,
    baseline: B,
    span_state: Option<S>,
    deadline: Instant,
    arm_duration: Duration,
    full_audit: bool,
}

struct ParticipantCore<F: ParticipantFabric> {
    fabric: Option<F>,
    topology: ProgExchangePlan,
    rank: usize,
    info: RankConnectInfo,
    memory: ExchangeMemory,
    peer_memories: Option<Vec<ExchangeMemory>>,
    local_ports: Vec<ActivePortPlan>,
    bound_ports: Vec<u8>,
    bindings: BTreeMap<u8, (n::Owner, WtdLease, u32)>,
    sequences: BTreeMap<u8, u32>,
    slots: Vec<Option<RankProgram>>,
    armed: Option<RankArmed<F::Queue, F::Baseline, F::SpanState>>,
    active: Option<u64>,
    queue_stats: Option<ExchangeQueueStats>,
    last_report: Option<ExchangeRunReport>,
    steady_clean: bool,
    device_span_timestamps: bool,
    connected: bool,
    failed: Option<DrainState>,
    timeout: Duration,
    job_deadline: Option<Instant>,
}

fn poll_single_port_until_idle<F: ParticipantFabric>(
    fab: &mut F,
    hw_port: u8,
    seq: u32,
    deadline: Instant,
    label: &str,
) -> Result<()> {
    loop {
        fab.check_stop()?;
        fab.poll_progress()?;
        fab.check_async_errors()?;
        let (state, fault) = fab.read_ctrl_status(hw_port)?;
        if state == n::FAULT || fault != 0 {
            let pc = fab.read_prog_ctrl(hw_port)?;
            return Err(format!(
                "{label}: hw {hw_port} NIC ARC faulted state={state} fault={fault} prog_state={} completed={} wait_polls={}",
                pc.state, pc.completed_exchanges, pc.wait_polls
            )
            .into());
        }
        let (complete, prog_state) = fab.read_prog_done_status(hw_port)?;
        if complete == seq && prog_state == PROG_STATE_IDLE {
            return Ok(());
        }
        if Instant::now() >= deadline {
            let pc = fab.read_prog_ctrl(hw_port)?;
            return Err(format!(
                "{label}: timeout waiting hw {hw_port} prog seq={seq} (issued={} complete={} state={} completed={})",
                pc.issued, pc.complete, pc.state, pc.completed_exchanges
            )
            .into());
        }
        std::hint::spin_loop();
    }
}

fn teardown_single_rank<F: ParticipantFabric>(
    topology: &ProgExchangePlan,
    local_ports: &[ActivePortPlan],
    fab: &mut F,
    port_seqs: &mut BTreeMap<u8, u32>,
    active_cg: Option<u64>,
) -> DrainState {
    // 1. Issue PROG_ABORT on all live local ports and wait until halted.
    let end = Instant::now() + Duration::from_millis(50);
    let halted = loop {
        let mut pending = false;
        for p in local_ports {
            let hw = p.link.local_port;
            let Ok(pc) = fab.read_prog_ctrl(hw) else {
                pending = true;
                continue;
            };
            if pc.arm != pc.issued {
                pending = true;
                continue;
            }
            if port_is_halted(&pc) {
                continue;
            }
            pending = true;
            if pc.state == PROG_STATE_RUNNING
                && port_seqs.get(&hw) == Some(&pc.issued)
                && fab
                    .read_ctrl(hw)
                    .is_ok_and(|c| c.state == n::READY && c.fault == 0)
            {
                let seq = next_seq(pc.issued);
                port_seqs.insert(hw, seq);
                if fab.write_prog_cmd(hw, ProgCmd::abort(seq)).is_ok() {
                    let _ = fab.publish_prog_arm(hw, seq);
                }
            }
        }
        if !pending {
            break true;
        }
        if Instant::now() >= end {
            break local_ports.iter().all(|p| {
                fab.read_prog_ctrl(p.link.local_port)
                    .is_ok_and(|pc| port_is_halted(&pc))
            });
        }
        let _ = fab.poll_progress();
        std::hint::spin_loop();
    };

    // Quiet window so up to 8 in-flight ring slots run out before QPS_RESET.
    let quiet = fab.teardown_quiet();
    let t_quiet = Instant::now();
    while t_quiet.elapsed() < quiet {
        let _ = fab.poll_progress();
        std::hint::spin_loop();
    }

    // 2. Section 7.3: destroy ALL local QPs FIRST (QPC VALID=0, zero parked sends).
    fab.destroy_all_qps();

    // 3. Disarm ONLY NIC-targeting monitors (0..24) silently.
    let safe = halted && fab.qps_closed_cleanly() && fab.retire_nic_monitors_only().is_ok();
    if !safe {
        return DrainState::NotDrained;
    }

    // 4. Drain any active local compute CG via bounded arr[0..=1] release.
    let mut compute_drained = true;
    if let Some(cg_target) = active_cg {
        if cg_target == CG_TARGET_UNKNOWN {
            compute_drained = false;
        } else {
            let release = sob_set(topology.sob_bounds.max_drain_arr_write as u16)
                .expect("plan validated max_drain_arr_write fits 15-bit SOB");
            compute_drained &= fab.write_sob(SOB_ARR0_IDX, release).is_ok();
            compute_drained &= fab.write_sob(SOB_ARR1_IDX, release).is_ok();
            let _ = fab.poll_progress();
            compute_drained &= matches!(fab.drain_compute_cg(cg_target, Duration::from_secs(2)), Ok(true));
        }
    }
    compute_drained &= fab.retire_armed_monitors().is_ok();

    // 5. NEVER clear any SOB if compute failed to drain!
    if compute_drained && fab.clear_all_sobs().is_ok() {
        DrainState::Drained
    } else {
        DrainState::NotDrained
    }
}

impl<F: ParticipantFabric> ParticipantCore<F> {
    fn new(
        fabric: F,
        topology: ProgExchangePlan,
        rank: usize,
        info: RankConnectInfo,
        memory: ExchangeMemory,
    ) -> Self {
        let local_ports = topology.active_ports_from(rank);
        let mut bound_ports: Vec<u8> = local_ports.iter().map(|p| p.link.local_port).collect();
        bound_ports.sort_unstable();
        bound_ports.dedup();
        Self {
            fabric: Some(fabric),
            timeout: Duration::from_secs(topology.timeout_secs),
            topology,
            rank,
            info,
            memory,
            peer_memories: None,
            local_ports,
            bound_ports,
            bindings: BTreeMap::new(),
            sequences: BTreeMap::new(),
            slots: (0..MAX_RESIDENT_PROGRAMS).map(|_| None).collect(),
            armed: None,
            active: None,
            queue_stats: None,
            last_report: None,
            steady_clean: false,
            device_span_timestamps: false,
            connected: false,
            failed: None,
            job_deadline: None,
        }
    }

    fn invalidate_steady_audit(&mut self) {
        self.steady_clean = false;
        for slot in self.slots.iter_mut().flatten() {
            slot.dir_verified = false;
        }
    }

    fn operation_deadline(&self) -> Instant {
        let end = Instant::now() + self.timeout;
        self.job_deadline.map_or(end, |deadline| end.min(deadline))
    }

    fn idle_connected(&self) -> Result<()> {
        if !self.connected {
            return Err("exchange participant is not connected (call connect() first)".into());
        }
        self.idle_any()
    }

    fn idle_any(&self) -> Result<()> {
        if self.failed.is_some() || self.armed.is_some() {
            return Err(ExchangeError::BusyWhileRunning.into());
        }
        if self.job_deadline.is_some_and(|end| Instant::now() >= end) {
            return Err("exchange job deadline".into());
        }
        self.fabric.as_ref().unwrap().check_stop()
    }

    fn connect(&mut self, peers: &[RankConnectInfo], timeout: Duration) -> Result<()> {
        if self.failed.is_some() {
            return Err(ExchangeError::BusyWhileRunning.into());
        }
        if self.connected {
            return Err("exchange participant is already connected".into());
        }
        if timeout.is_zero() || timeout > Duration::from_secs(300) {
            return Err("exchange participant connect timeout must be in (0, 300s]".into());
        }
        // Validate every peer record BEFORE touching hardware.
        let ordered = validate_peer_set(&self.info, peers)?;
        let peer_memories = ordered
            .iter()
            .map(RankConnectInfo::memory)
            .collect::<Result<Vec<_>>>()?;

        self.timeout = timeout;
        let deadline = Instant::now() + timeout;
        let setup = (|| -> Result<BTreeMap<u8, (n::Owner, WtdLease, u32)>> {
            let fab = self.fabric.as_mut().unwrap();
            let va = fab.hbm_va();
            let len = fab.hbm_bytes();
            let shared = fab.shared_device_va();
            let core = fab.shared_core_addr();
            let sb = fab.shared_bytes();
            self.topology.check_shared_layout(core, sb, false)?;
            if len < self.topology.hbm_layout.total_hbm_bytes
                || !safe_hbm_pool(va as u32, (va >> 32) as u32, len)
                || core != shared as u32
                || !safe_hbm_pool(core, (shared >> 32) as u32, u32::try_from(sb)?)
                || (shared < va + u64::from(len) && va < shared + sb)
            {
                return Err("invalid local exchange arena mapping".into());
            }

            // Phase 2: Transition local QPs INIT -> RTR -> RTS using peer QPNs.
            fab.connect_peers(&self.topology, self.rank, &ordered)?;

            // Stage 1: Clear local network SOBs, audit pool monitors idle,
            // authenticate & bind every local active NIC ARC via local WTD_PROBE.
            fab.clear_all_sobs()?;
            fab.audit_pool_monitors_idle()?;
            let expected_caps = n::caps(n::NIC_UP) | CAP_WTD | CAP_WTD_PROG;
            let mut bound = BTreeMap::new();
            for (p_idx, p) in self.local_ports.iter().enumerate() {
                let hw = p.link.local_port;
                let hw_u32 = u32::from(hw);
                let ctrl0 = fab.read_ctrl(hw)?;
                if ctrl0.magic != n::MAGIC
                    || ctrl0.abi != n::ABI
                    || ctrl0.caps != expected_caps
                    || ctrl0.state != n::UNBOUND
                    || ctrl0.fault != 0
                    || ctrl0.arc != 45 + hw_u32
                {
                    return Err(format!(
                        "rank {} hw {hw}: NIC ARC header mismatch magic={:#x} abi={} caps={:#x} state={} fault={} arc={}",
                        self.rank, ctrl0.magic, ctrl0.abi, ctrl0.caps, ctrl0.state, ctrl0.fault, ctrl0.arc
                    )
                    .into());
                }
                let hb0 = ctrl0.heartbeat;
                let hb_t0 = Instant::now();
                while fab.read_ctrl(hw)?.heartbeat == hb0 {
                    fab.check_stop()?;
                    fab.poll_progress()?;
                    if hb_t0.elapsed() > Duration::from_millis(500) {
                        return Err(format!(
                            "rank {} hw {hw}: NIC ARC heartbeat stalled at {hb0}",
                            self.rank
                        )
                        .into());
                    }
                    std::hint::spin_loop();
                }

                let qpn = fab.local_qpn(p.dst_card, p.sub_nic)?;
                let (up_ports, out_ports) = qprobe::scale_up_port_masks(&ctrl0)?;
                let cookie = 0x1751_0001u32
                    .wrapping_add(((self.rank as u32) * 32 + (p_idx as u32)) * 17)
                    | 1;
                let dst_info = &ordered[p.dst_card];
                let owner = n::Owner {
                    cookie,
                    role: n::NIC_UP,
                    arc: ctrl0.arc,
                    rank: ctrl0.rank,
                    engines: ctrl0.engines,
                    queue_mask: 3,
                    up_ports,
                    out_ports,
                    slot: hw_u32,
                    qpn,
                    comm: 0,
                    peer: u32::from(self.topology.modules[p.dst_card]),
                    pool_lo: va as u32,
                    pool_hi: (va >> 32) as u32,
                    pool_bytes: len,
                    sob_lbw: G2CF_NET_SOB_BASE * 4
                        + g2cf_proto::network::sm2::SM2_BASE_LBW
                        + NET_TRIG_OFFSET * 4,
                    sob_count: 40,
                    ..n::Owner::default()
                };
                let (src_sram_lo, src_sram_bytes) = fab.sram_pool();
                let (dst_sram_lo, dst_sram_bytes) = dst_info.sram_pool();
                let lease = WtdLease {
                    magic: WTD_MAGIC,
                    abi: n::ABI,
                    cookie,
                    local_ack_sob: local_ack_sob_for_port(hw_u32),
                    remote_pool_lo: dst_info.hbm_va() as u32,
                    remote_pool_hi: (dst_info.hbm_va() >> 32) as u32,
                    remote_pool_bytes: dst_info.hbm_bytes(),
                    remote_sob_lbw: PROG_ARR0_LBW,
                    remote_sob_count: 2,
                    peer_module: u32::from(self.topology.modules[p.dst_card]),
                    peer_port: u32::from(p.link.remote_port),
                    wq_size: dst_info.wq_size(),
                    timeout_polls: WTD_MAX_TIMEOUT,
                    local_sram_lo: src_sram_lo,
                    local_sram_bytes: src_sram_bytes,
                    remote_sram_lo: dst_sram_lo,
                    remote_sram_bytes: dst_sram_bytes,
                    reserved: [0; 15],
                };
                owner
                    .validate()
                    .map_err(|e| format!("Owner invalid rank {} hw {hw}: {e:?}", self.rank))?;
                lease
                    .validate(&owner)
                    .map_err(|e| format!("WtdLease invalid rank {} hw {hw}: {e:?}", self.rank))?;

                fab.write_owner(hw, owner)?;
                fab.write_wtd_lease(hw, lease)?;
                fab.write_mode(hw, n::MAILBOX)?;
                fab.publish_bind(hw, cookie)?;

                let bind_dl = deadline.min(Instant::now() + Duration::from_secs(2));
                loop {
                    fab.check_stop()?;
                    fab.poll_progress()?;
                    let c = fab.read_ctrl(hw)?;
                    if c.state == n::FAULT || c.fault != 0 {
                        return Err(format!(
                            "rank {} hw {hw} bind probe faulted state={} fault={}",
                            self.rank, c.state, c.fault
                        )
                        .into());
                    }
                    if c.state == n::READY {
                        break;
                    }
                    if Instant::now() >= bind_dl {
                        return Err(format!(
                            "rank {} hw {hw} bind probe timed out",
                            self.rank
                        )
                        .into());
                    }
                    std::hint::spin_loop();
                }
                let ack = fab.read_sob(hw_u32)? & SOB_MAX_VAL;
                if ack != 1 {
                    return Err(format!(
                        "rank {} hw {hw} bind WTD_PROBE local_ack_sob={ack}, expected 1",
                        self.rank
                    )
                    .into());
                }
                fab.clear_sob(hw_u32)?;

                let fence_addr = nic_qman_fence3_addr(hw)
                    .map_err(|e| format!("nic_qman_fence3_addr({hw}): {e:?}"))?;
                fab.configure_monitor_unarmed(MonitorArmConfig {
                    mon_idx: hw_u32,
                    sob_idx: NET_TRIG_OFFSET + p.trig_lane * 3,
                    target: 1,
                    dst_lbw64: fence_addr,
                    payload_data: 1,
                    retire_by_firing: false,
                })?;
                bound.insert(hw, (owner, lease, qpn));
            }
            Ok(bound)
        })();

        match setup {
            Ok(bindings) => {
                self.bindings = bindings;
                self.peer_memories = Some(peer_memories);
                self.connected = true;
                Ok(())
            }
            Err(e) => {
                self.active = Some(CG_TARGET_UNKNOWN);
                Err(self.stop_on_error(e))
            }
        }
    }

    fn register_with(
        &mut self,
        slot: u8,
        graph: &ExchangeGraph<'_>,
        layout: ExchangeLayout,
        stage: impl FnOnce(&mut F, &ExchangeGraph<'_>, ExchangeLayout) -> Result<ExchangeImage>,
    ) -> Result<()> {
        self.idle_connected()?;
        let deadline = self.operation_deadline();
        let ix = usize::from(slot);
        if ix >= self.slots.len() {
            return Err(ExchangeError::BadProgramSlot { slot }.into());
        }
        let plan = graph.plan;
        if plan.modules() != self.topology.modules {
            return Err(ExchangeError::BadModules.into());
        }
        graph.validate(self.rank, self.memory)?;
        let boundary = ProgramBoundarySpans::from_dag_nodes(
            &graph.nodes,
            &graph.buffers,
            plan.inter_step_barrier(),
        )?;
        let mut boundaries = vec![boundary.clone()];
        for (i, old) in self.slots.iter().enumerate() {
            if let Some(old) = old.as_ref().filter(|_| i != ix) {
                boundaries.push(old.card.boundary.clone());
            }
        }
        validate_cross_step_receive_reuse(&boundaries)?;

        let fab = self.fabric.as_mut().unwrap();
        let mut tables = Vec::new();
        let local_plan_ports: Vec<PlanPort> = plan
            .ports()
            .iter()
            .copied()
            .filter(|p| p.src_card == self.rank)
            .collect();
        if local_plan_ports.len() != self.local_ports.len() {
            return Err(ExchangeError::BadModules.into());
        }
        for (port, link) in local_plan_ports.iter().zip(&self.local_ports) {
            if (port.src_card, port.dst_card, port.sub_nic, port.link)
                != (link.src_card, link.dst_card, link.sub_nic, link.link)
            {
                return Err(ExchangeError::BadModules.into());
            }
            if port.active_exchanges == 0 {
                continue;
            }
            let hw = port.link.local_port;
            let (owner, lease, qpn) = &self.bindings[&hw];
            let (descs, crc) = plan.build_port_descs(self.rank, port.dst_card, port.sub_nic)?;
            let trig = trig_base_for_lane(u32::from(port.sub_nic)).ok_or("bad lane")?;
            validate_desc_table(owner, lease, trig, &descs)
                .map_err(|e| format!("invalid descriptor table {e:?}"))?;
            let off = table_offset(plan.card_count(), ix, link.src_table_slot)?;
            if off + SHARED_TABLE_STRIDE > fab.shared_bytes() {
                return Err(
                    format!("rank {} slot {slot} table exceeds reserved shared HBM", self.rank)
                        .into(),
                );
            }
            let lo = fab
                .shared_core_addr()
                .checked_add(u32::try_from(off)?)
                .ok_or("table overflow")?;
            let seq = next_seq(*self.sequences.get(&hw).unwrap_or(&0));
            let cmd = ProgCmd::register(
                seq,
                u32::from(slot),
                lo,
                port.active_exchanges,
                crc,
                NET_MON_BASE + u32::from(hw),
                trig,
                NIC_REGISTER_WAITER,
            );
            cmd.validate(owner, lease, *qpn, seq)
                .map_err(|e| format!("invalid REGISTER {e:?}"))?;
            tables.push((*port, cmd, off, serialize_descs(&descs)));
        }

        let image = stage(fab, graph, layout)?;
        let digest = plan.schedule_digest();
        let old_slot = self.slots[ix].take();
        let result = (|| -> Result<Vec<PortProgram>> {
            if let Some(old) = old_slot {
                fab.release_replaced_image(old.card.image)?;
            }
            let mut ports = Vec::with_capacity(tables.len());
            for (port, cmd, off, table) in tables {
                fab.check_stop()?;
                if Instant::now() >= deadline {
                    return Err("exchange job deadline".into());
                }
                let hw = port.link.local_port;
                fab.upload_internal(fab.shared_device_va() + off, &table)?;
                let (arm_w, complete_w, prog_state, _) = fab.read_prog_idle_snapshot(hw)?;
                if prog_state != PROG_STATE_IDLE || arm_w != complete_w {
                    return Err("REGISTER while busy".into());
                }
                self.sequences.insert(hw, cmd.seq);
                fab.write_prog_cmd(hw, cmd)?;
                fab.publish_prog_arm(hw, cmd.seq)?;
                poll_single_port_until_idle(fab, hw, cmd.seq, deadline, "REGISTER")?;
                let pc = fab.read_prog_ctrl(hw)?;
                let entry = fab.read_prog_dir_entry(hw, u32::from(slot))?;
                if entry
                    != (ProgDirEntry {
                        valid: 1,
                        prog_gen: pc.last_reg_gen,
                        count: cmd.count,
                        hbm_lo: cmd.hbm_lo,
                        crc32: cmd.crc32,
                        mon_row: cmd.mon_row,
                        trig_sob_base: cmd.trig_sob_base,
                        waiter_packed: cmd.waiter_packed,
                    })
                    || entry.prog_gen == 0
                {
                    return Err("REGISTER directory mismatch".into());
                }
                ports.push(PortProgram {
                    port,
                    entry,
                    before: 0,
                });
            }
            Ok(ports)
        })();
        let ports = match result {
            Ok(ports) => ports,
            Err(e) => return Err(self.stop_on_error(e)),
        };
        let early_arr_caps = [
            plan.steps()
                .first()
                .map_or(0, |s| u32::from(s.expected_arrivals)),
            if plan.is_two_in_flight() {
                plan.steps()
                    .get(1)
                    .map_or(0, |s| u32::from(s.expected_arrivals))
            } else {
                0
            },
        ];
        self.steady_clean = false;
        self.slots[ix] = Some(RankProgram {
            card: CardProgram {
                image,
                boundary,
                digest,
            },
            ports,
            expected_triggers: residual_triggers(plan),
            early_arr_caps,
            dir_verified: false,
        });
        Ok(())
    }

    fn arm(&mut self, slot: u8) -> Result<()> {
        self.idle_connected()?;
        let ix = usize::from(slot);
        if self.slots.get(ix).and_then(Option::as_ref).is_none() {
            return Err(ExchangeError::BadProgramSlot { slot }.into());
        }
        self.arm_checked(slot, ix)
            .map_err(|e| self.stop_on_error(e))
    }

    fn arm_checked(&mut self, slot: u8, ix: usize) -> Result<()> {
        let arm_start = Instant::now();
        let deadline = self.operation_deadline();
        let full_audit = !self.steady_clean;
        let full_dir = full_audit || !self.slots[ix].as_ref().unwrap().dir_verified;
        let span_timestamps = self.device_span_timestamps;
        let p = self.slots[ix].as_mut().unwrap();
        let fab = self.fabric.as_mut().unwrap();

        // Fail closed on any pre-arm audit mismatch: mark active unknown until prepare succeeds.
        self.active = Some(CG_TARGET_UNKNOWN);
        fab.check_async_errors()?;
        if full_audit {
            fab.audit_pool_monitors_idle()?;
        } else {
            for &hw in &self.bound_ports {
                let st = fab.read_mon_status(u32::from(hw))?;
                if !g2cf_proto::network::sm2::is_mon_status_idle(st) {
                    return Err(
                        format!("rank {} port {hw} monitor not idle: {st:#x}", self.rank).into(),
                    );
                }
            }
        }
        let check_pre_arm_sob = |idx: u32, got: u32| -> Result<()> {
            if idx == NET_ARR_OFFSET {
                // Staggered multi-process peers may already have sent step 0 into arr[0].
                if got > p.early_arr_caps[0] {
                    return Err(format!(
                        "rank {} arr[0] value {got} exceeds step-0 arrival bound {}",
                        self.rank, p.early_arr_caps[0]
                    )
                    .into());
                }
            } else if idx == NET_ARR_OFFSET + 1 {
                // On 2-in-flight plans, peers may also have sent step 1 into arr[1].
                if got > p.early_arr_caps[1] {
                    return Err(format!(
                        "rank {} arr[1] value {got} exceeds step-1 arrival bound {}",
                        self.rank, p.early_arr_caps[1]
                    )
                    .into());
                }
            } else if got != 0 {
                return Err(format!("rank {} residual network counter {idx}", self.rank).into());
            }
            Ok(())
        };
        if full_audit {
            for i in 0..g2cf_proto::network::sm2::NET_SOB_COUNT {
                check_pre_arm_sob(i, fab.read_sob(i)?)?;
            }
        } else {
            for &hw in &self.bound_ports {
                let i = u32::from(hw);
                check_pre_arm_sob(i, fab.read_sob(i)?)?;
            }
            for i in NET_TRIG_OFFSET..g2cf_proto::network::sm2::NET_SOB_COUNT {
                check_pre_arm_sob(i, fab.read_sob(i)?)?;
            }
        }

        let PreparedCompute {
            queue,
            baseline,
            span,
        } = fab.prepare_compute(&p.card.image, span_timestamps)?;
        self.active = None;

        let mut commands = Vec::with_capacity(p.ports.len());
        for port in &mut p.ports {
            let hw = port.port.link.local_port;
            let (arm_w, complete_w, prog_state, pulses) = fab.read_prog_idle_snapshot(hw)?;
            let dir_ok = if full_dir {
                fab.read_prog_dir_entry(hw, u32::from(slot))? == port.entry
            } else {
                let (prog_gen, valid) = fab.read_prog_dir_header(hw, u32::from(slot))?;
                prog_gen == port.entry.prog_gen && valid == 1
            };
            if !dir_ok || prog_state != PROG_STATE_IDLE || complete_w != arm_w {
                return Err(
                    format!("rank {} port {hw} busy or stale directory", self.rank).into(),
                );
            }
            let seq = next_seq(self.sequences[&hw]);
            let cmd = ProgCmd::launch(seq, u32::from(slot), port.entry.prog_gen);
            let (owner, lease, qpn) = &self.bindings[&hw];
            cmd.validate(owner, lease, *qpn, seq)
                .map_err(|e| format!("invalid LAUNCH {e:?}"))?;
            commands.push((hw, cmd));
            port.before = pulses;
        }
        for (hw, cmd) in commands {
            fab.check_stop()?;
            if Instant::now() >= deadline {
                return Err("exchange job deadline".into());
            }
            self.sequences.insert(hw, cmd.seq);
            fab.write_prog_cmd(hw, cmd)?;
            fab.publish_prog_arm(hw, cmd.seq)?;
        }
        for port in &p.ports {
            let hw = port.port.link.local_port;
            let id = NET_SOB_BASE + NET_TRIG_OFFSET + 3 * u32::from(port.port.sub_nic);
            loop {
                fab.check_stop()?;
                fab.poll_progress()?;
                fab.check_async_errors()?;
                let (state, fault) = fab.read_ctrl_status(hw)?;
                if fault != 0 || state != n::READY || Instant::now() >= deadline {
                    return Err(format!(
                        "rank {} port {hw} first arm failed, state {state} fault {fault}",
                        self.rank
                    )
                    .into());
                }
                let (issued, prog_state) = fab.read_prog_run_status(hw)?;
                if issued == self.sequences[&hw]
                    && prog_state == PROG_STATE_RUNNING
                    && is_mon_status_armed_for_id(fab.read_mon_status(u32::from(hw))?, id)
                {
                    break;
                }
                std::hint::spin_loop();
            }
        }
        if full_dir {
            p.dir_verified = true;
        }
        self.armed = Some(RankArmed {
            slot: ix,
            queue,
            baseline,
            span_state: span,
            deadline,
            arm_duration: arm_start.elapsed(),
            full_audit,
        });
        Ok(())
    }

    fn submit_report(&mut self) -> Result<ExchangeRunReport> {
        let total_start = Instant::now();
        let mut armed = self.armed.take().ok_or("no armed exchange program")?;
        let full_audit = armed.full_audit || !self.steady_clean;
        let p = self.slots[armed.slot].as_ref().unwrap();
        let fab = self.fabric.as_mut().unwrap();
        let result = (|| -> Result<ExchangeRunReport> {
            // Phase 1: Recheck all armed local ports before first compute doorbell.
            let t_pre = Instant::now();
            for pp in &p.ports {
                fab.check_stop()?;
                let hw = pp.port.link.local_port;
                fab.check_async_errors()?;
                let (state, fault) = fab.read_ctrl_status(hw)?;
                let (issued, active_prog, active_gen, prog_state) =
                    fab.read_prog_armed_status(hw)?;
                if fault != 0
                    || state != n::READY
                    || prog_state != PROG_STATE_RUNNING
                    || issued != self.sequences[&hw]
                    || active_gen != pp.entry.prog_gen
                    || active_prog != armed.slot as u32
                {
                    return Err(format!(
                        "rank {} port {hw} lost armed program before submit",
                        self.rank
                    )
                    .into());
                }
            }
            let pre_submit_check = t_pre.elapsed();

            // Phase 2: Feed local compute batches and sample one local NIC port per round.
            let t_drain = Instant::now();
            let mut port_cursor = 0usize;
            loop {
                fab.check_stop()?;
                fab.poll_progress()?;
                if Instant::now() >= armed.deadline {
                    return Err("compute exchange deadline".into());
                }
                let mut issued = false;
                if F::queue_pending(&armed.queue) {
                    fab.check_stop()?;
                    fab.check_async_errors()?;
                    if Instant::now() >= armed.deadline {
                        return Err("armed program expired".into());
                    }
                    issued |= fab.submit_compute(&mut armed.queue, &mut self.active)?;
                } else if let Some(t) = self.active {
                    fab.check_async_errors()?;
                    if fab.wait_compute_cg(t, Duration::ZERO)? {
                        self.active = Some(CG_TARGET_UNKNOWN);
                        fab.verify_compute(t, &p.card.image, &armed.baseline)?;
                        self.active = None;
                    }
                }
                if self.active.is_none() && !F::queue_pending(&armed.queue) {
                    break;
                }
                if !p.ports.is_empty() {
                    let pp = &p.ports[port_cursor];
                    port_cursor = (port_cursor + 1) % p.ports.len();
                    let hw = pp.port.link.local_port;
                    let (state, fault) = fab.read_ctrl_status(hw)?;
                    if fault != 0 || state != n::READY {
                        return Err(format!(
                            "rank {} port {hw} exchange fault {fault}",
                            self.rank
                        )
                        .into());
                    }
                }
                if !issued {
                    std::hint::spin_loop();
                }
            }
            let submit_to_drain = t_drain.elapsed();

            // Phase 3: Exact local port completion, markers, ACK, monitor, and SOB audit.
            let t_post = Instant::now();
            self.active = Some(CG_TARGET_UNKNOWN);
            for pp in &p.ports {
                let hw = pp.port.link.local_port;
                let seq = self.sequences[&hw];
                poll_single_port_until_idle(fab, hw, seq, armed.deadline, "exchange")?;
                let (completed_exchanges, pulses) = fab.read_prog_completion_counts(hw)?;
                if completed_exchanges != pp.entry.count
                    || pulses.wrapping_sub(pp.before) != u64::from(pp.entry.count)
                    || fab.read_prog_markers(hw)? != [0; 8]
                {
                    return Err(
                        format!("rank {} port {hw} completion mismatch", self.rank).into(),
                    );
                }
                loop {
                    fab.check_stop()?;
                    fab.poll_progress()?;
                    fab.check_async_errors()?;
                    let got = fab.read_sob(u32::from(hw))?;
                    if got == pp.port.expected_local_acks {
                        break;
                    }
                    if got > pp.port.expected_local_acks || Instant::now() >= armed.deadline {
                        return Err(format!(
                            "rank {} port {hw} ACK mismatch {got}",
                            self.rank
                        )
                        .into());
                    }
                    std::hint::spin_loop();
                }
            }
            let expected_sob = |i: u32| -> u32 {
                if i < NET_TRIG_OFFSET {
                    p.ports
                        .iter()
                        .find(|pp| u32::from(pp.port.link.local_port) == i)
                        .map_or(0, |pp| pp.port.expected_local_acks)
                } else if i < NET_ARR_OFFSET {
                    p.expected_triggers[(i - NET_TRIG_OFFSET) as usize]
                } else {
                    0
                }
            };
            if full_audit {
                fab.audit_pool_monitors_idle()?;
            } else {
                for &hw in &self.bound_ports {
                    let st = fab.read_mon_status(u32::from(hw))?;
                    if !g2cf_proto::network::sm2::is_mon_status_idle(st) {
                        return Err(format!(
                            "rank {} port {hw} monitor not idle after drain: {st:#x}",
                            self.rank
                        )
                        .into());
                    }
                }
            }
            fab.check_async_errors()?;
            if full_audit {
                for i in 0..g2cf_proto::network::sm2::NET_SOB_COUNT {
                    let expected = expected_sob(i);
                    if fab.read_sob(i)? != expected {
                        return Err(format!(
                            "rank {} SOB {} expected {expected}",
                            self.rank,
                            NET_SOB_BASE + i
                        )
                        .into());
                    }
                }
            } else {
                for &hw in &self.bound_ports {
                    let i = u32::from(hw);
                    let expected = expected_sob(i);
                    if fab.read_sob(i)? != expected {
                        return Err(format!(
                            "rank {} SOB {} expected {expected}",
                            self.rank,
                            NET_SOB_BASE + i
                        )
                        .into());
                    }
                }
                for i in NET_TRIG_OFFSET..g2cf_proto::network::sm2::NET_SOB_COUNT {
                    let expected = expected_sob(i);
                    if fab.read_sob(i)? != expected {
                        return Err(format!(
                            "rank {} SOB {} expected {expected}",
                            self.rank,
                            NET_SOB_BASE + i
                        )
                        .into());
                    }
                }
            }
            let post_audit = t_post.elapsed();

            // Phase 4: Clear only verified non-zero local ACK, trigger, and compute SOBs.
            let t_clear = Instant::now();
            for pp in &p.ports {
                if pp.port.expected_local_acks != 0 {
                    fab.clear_sob(u32::from(pp.port.link.local_port))?;
                }
            }
            for (t, &exp) in p.expected_triggers.iter().enumerate() {
                if exp != 0 {
                    fab.clear_sob(NET_TRIG_OFFSET + t as u32)?;
                }
            }
            fab.clear_compute(&p.card.image)?;
            let clear_counters = t_clear.elapsed();

            self.active = None;
            self.steady_clean = true;
            let (device_span_ticks, device_entry_exit_ticks) =
                if let Some(state) = armed.span_state {
                    let (span, pair) = fab.read_device_span(state)?;
                    (Some(vec![span]), Some(vec![pair]))
                } else {
                    (None, None)
                };
            let stats = F::queue_stats(&armed.queue);
            let report = ExchangeRunReport {
                arm_duration: armed.arm_duration,
                pre_submit_check,
                submit_to_drain,
                post_audit,
                clear_counters,
                total: total_start.elapsed(),
                queue_stats: vec![stats],
                device_span_ticks,
                device_entry_exit_ticks,
            };
            self.queue_stats = Some(stats);
            self.last_report = Some(report.clone());
            Ok(report)
        })();
        result.map_err(|e| self.stop_on_error(e))
    }

    fn stop_on_error(&mut self, error: Box<dyn std::error::Error>) -> Box<dyn std::error::Error> {
        let drain = self.abort();
        format!("{error} ({})", drain.as_str()).into()
    }

    fn abort(&mut self) -> DrainState {
        if let Some(state) = self.failed {
            return state;
        }
        self.armed = None;
        self.steady_clean = false;
        let fab = self.fabric.as_mut().unwrap();
        if !fab.card_healthy() {
            self.active = Some(CG_TARGET_UNKNOWN);
        }
        let state = teardown_single_rank(
            &self.topology,
            &self.local_ports,
            fab,
            &mut self.sequences,
            self.active,
        );
        self.failed = Some(state);
        state
    }
}

// ---------- Public live per-rank multi-process API ----------

/// Exclusive live owner for ONE card (`rank`) participating in a multi-process
/// card-started exchange group (`2..=8` cards).
///
/// Preserves every fail-closed safety invariant of [`ExchangeSession`]:
/// uncoordinated Section 7.3 teardown (`PROG_ABORT` -> `destroy_all_qps` FIRST
/// -> disarm NIC monitors -> bounded compute drain -> never clear SOBs on
/// `NotDrained` and retain SCAL mappings until process exit).
pub struct ExchangeParticipant {
    core: ParticipantCore<LiveSingleRankFabric>,
    health: CardHealthSnapshot,
}

impl ExchangeParticipant {
    /// Attach one [`DagSession`] (opened via [`DagSession::open_exchange`] or
    /// [`DagSession::open_exchange_for_scale`]) as `rank` in the group
    /// `modules` (`2..=8` distinct HLS2 module IDs).
    ///
    /// Allocates local PD/CQs/QPs (`INIT`, zero wire packets) and returns
    /// `(ExchangeParticipant, RankConnectInfo)`. Exchange the serialized
    /// [`RankConnectInfo::to_bytes`] across processes and pass all peer records
    /// to [`Self::connect`].
    pub fn attach(
        mut dag: DagSession,
        modules: &[u8],
        rank: usize,
    ) -> Result<(Self, RankConnectInfo)> {
        let n = modules.len();
        if !(2..=HLS2_MODULES).contains(&n) || rank >= n {
            return Err(ExchangeError::BadCardCount { cards: n }.into());
        }
        let scale = dag.exchange_scale()?;
        let wide = dag.exchange_wide()?;
        let topology = ExchangeSession::topology(modules, DEFAULT_TIMEOUT_SECS, scale)?;
        let (sysfs, allocation, tables) = dag.exchange_info()?;
        if sysfs.module_id != modules[rank] {
            return Err(format!(
                "attached DagSession module {} disagrees with modules[{rank}]={}",
                sysfs.module_id, modules[rank]
            )
            .into());
        }
        let memory = ExchangeMemory::offline_for_cards(allocation, n)?;
        topology.check_shared_layout(tables.address() as u32, tables.bytes(), false)?;
        let joined = crate::runtime::collective::nic_card::verify_joined_images(n)?;
        if dag.has_compact_mme() != joined.compact
            || dag.has_sram_b_mme() != joined.sram_b
            || wide != joined.wide
        {
            return Err("joined MME or wide shared configuration changed between open and attach".into());
        }
        let current = discover_cards_sysfs()?;
        if current.get(&sysfs.module_id) != Some(sysfs) {
            return Err("exchange module identity changed".into());
        }
        dag.join_ready(Duration::from_secs(DEFAULT_TIMEOUT_SECS))?;
        let health = dag.take_exchange_health()?;
        let (mut fab, qpns) = match LiveSingleRankFabric::attach(&topology, rank, dag) {
            Ok(v) => v,
            Err(e) => {
                check_closed(std::slice::from_ref(&health))?;
                return Err(e);
            }
        };
        if let Err(e) = fab.upload(memory.dummy_tx.address(), &[0; 64]) {
            let _ = fab.disconnect(&health, true);
            return Err(format!("exchange participant dummy_tx upload failed: {e}").into());
        }
        let (sram_lo, sram_bytes) = fab.sram_pool();
        let info = RankConnectInfo::new(
            modules,
            rank,
            joined.compact,
            wide,
            scale,
            fab.hbm_va(),
            fab.hbm_bytes(),
            sram_lo,
            sram_bytes,
            DEFAULT_WQ_SIZE,
            qpns,
        )?;
        Ok((
            Self {
                core: ParticipantCore::new(fab, topology, rank, info, memory),
                health,
            },
            info,
        ))
    }

    /// Validate all peer [`RankConnectInfo`] records, transition this rank's
    /// scale-up QPs to `RTS`, and bind all local scale-up NIC ARCs (`WTD_PROBE`).
    ///
    /// Accepts either all `N` records (including self, verified equal) or the
    /// `N - 1` remote peer records in any order.
    pub fn connect(&mut self, peers: &[RankConnectInfo], timeout: Duration) -> Result<()> {
        self.core.connect(peers, timeout)
    }

    /// True once [`Self::connect`] completed cleanly.
    pub fn is_connected(&self) -> bool {
        self.core.connected
    }

    /// Zero-based rank index of this participant (`0..modules().len()`).
    pub fn rank(&self) -> usize {
        self.core.rank
    }

    /// Physical HLS2 module ID (`0..8`) owned by this participant.
    pub fn module_id(&self) -> u8 {
        self.core.info.module_id()
    }

    /// Ordered HLS2 module IDs for the whole group.
    pub fn modules(&self) -> &[u8] {
        &self.core.topology.modules
    }

    /// This rank's own [`RankConnectInfo`] descriptor.
    pub fn connect_info(&self) -> &RankConnectInfo {
        &self.core.info
    }

    /// This rank's local [`ExchangeMemory`] partition.
    pub fn memory(&self) -> ExchangeMemory {
        self.core.memory
    }

    /// All `N` ranks' [`ExchangeMemory`] partitions in rank order (`None` before [`Self::connect`]).
    pub fn peer_memories(&self) -> Option<&[ExchangeMemory]> {
        self.core.peer_memories.as_deref()
    }

    /// Enable or disable opt-in 50 MHz PSOC entry/exit timestamp markers on MME CP0.
    pub fn set_device_span_timestamps(&mut self, enabled: bool) -> Result<()> {
        self.core.idle_any()?;
        self.core.device_span_timestamps = enabled;
        Ok(())
    }

    /// Whether opt-in MME CP0 entry/exit device span timestamps are enabled.
    pub fn device_span_timestamps(&self) -> bool {
        self.core.device_span_timestamps
    }

    fn card(&self) -> Result<&DagSession> {
        self.core.fabric.as_ref().unwrap().dag()
    }

    fn local<T>(&mut self, f: impl FnOnce(&mut DagSession) -> Result<T>) -> Result<T> {
        self.core.idle_any()?;
        let fab = self.core.fabric.as_mut().unwrap();
        let card = fab.dag_mut()?;
        let result = f(card);
        if card.exchange_info().is_err() {
            self.core.active = Some(CG_TARGET_UNKNOWN);
            self.abort();
            return Err(format!(
                "rank {} failed: {} (NOT_DRAINED)",
                self.core.rank,
                result
                    .err()
                    .map_or_else(|| "tainted session".into(), |e| e.to_string())
            )
            .into());
        }
        result
    }

    /// Get this rank's leased buffer for ordinary programs or exchange graphs.
    pub fn exchange_buffer(&self) -> Result<ResidentBuffer> {
        self.core.idle_any()?;
        self.card()?.exchange_buffer()
    }

    /// Allocate ordinary 64-bit data outside the exchange lease.
    pub fn alloc_hbm(&mut self, bytes: u64) -> Result<ResidentBuffer> {
        self.local(|d| d.alloc_hbm(bytes))
    }

    /// Allocate resident SRAM. Only the range in [`ExchangeMemory`] is valid for NIC traffic.
    pub fn alloc_sram(&mut self, bytes: u64) -> Result<ResidentBuffer> {
        self.local(|d| d.alloc_sram(bytes))
    }

    /// Allocate Compact route words in the private 256 MiB HBM2 window.
    pub fn alloc_compact_routes(&mut self, bytes: u64) -> Result<ResidentBuffer> {
        self.local(|d| d.alloc_compact_routes(bytes))
    }

    /// Stage one authenticated kernel in this rank's private code pool.
    pub fn stage_kernel(&mut self, kernel: &Authenticated<'_>) -> Result<StagedKernel> {
        self.local(|d| d.stage_kernel(kernel))
    }

    /// Enable or disable G2R1 MME completion reports on this Compact card while idle.
    pub fn set_mme_completion_reports(&mut self, enabled: bool) -> Result<()> {
        self.local(|d| d.set_mme_completion_reports(enabled))
    }

    /// Whether G2R1 MME completion reports are currently enabled on this card.
    pub fn mme_completion_reports(&self) -> Result<bool> {
        self.core.idle_any()?;
        Ok(self.card()?.mme_completion_reports())
    }

    /// Active [`CompactSetupPolicy`] on this card.
    pub fn compact_setup_policy(&self) -> Result<CompactSetupPolicy> {
        self.core.idle_any()?;
        Ok(self.card()?.compact_setup_policy())
    }

    /// Configure [`CompactSetupPolicy`] on this Compact card while idle.
    pub fn set_compact_setup_policy(&mut self, policy: CompactSetupPolicy) -> Result<()> {
        self.local(|d| d.set_compact_setup_policy(policy))
    }

    /// Prepare ordinary single-card work between drained exchanges.
    pub fn prepare_local(
        &mut self,
        bind: impl FnOnce(&DagBinder<'_>) -> Result<Vec<Node>>,
    ) -> Result<PreparedDag> {
        self.local(|d| d.prepare(bind))
    }

    /// Prepare ordinary multi-window tiled work with explicit scratch reuse while idle.
    pub fn prepare_tiled_windows_reusing(
        &mut self,
        reuse: &[Span],
        bind: impl FnOnce(&DagBinder<'_>) -> Result<Vec<Node>>,
    ) -> Result<PreparedDag> {
        self.local(|d| d.prepare_tiled_windows_reusing(reuse, bind))
    }

    /// Run an ordinary program prepared before or after attaching.
    /// Invalidates steady-state exchange audit state so the next exchange run
    /// performs a full local network monitor, SOB, and directory check.
    pub fn run_local(&mut self, program: &PreparedDag) -> Result<RunReport> {
        self.core.invalidate_steady_audit();
        self.local(|d| d.run(program))
    }

    /// Release the command pages of a drained ordinary program.
    pub fn release_local(&mut self, program: PreparedDag) -> Result<()> {
        self.local(|d| d.release(program))
    }

    /// Transfer a subspan of one resident data allocation while idle.
    pub fn upload(&mut self, span: Span, bytes: &[u8]) -> Result<()> {
        self.local(|d| {
            if bytes.len() as u64 != span.bytes()
                || !d.exchange_binder()?.1.iter().any(|b| b.contains(span))
            {
                return Err(ExchangeError::BadBufferSpan.into());
            }
            d.exchange_upload(span, bytes)
        })
    }

    /// Read resident data only while idle after drain.
    pub fn download(&mut self, span: Span) -> Result<Vec<u8>> {
        self.local(|d| {
            if !d.exchange_binder()?.1.iter().any(|b| b.contains(span)) {
                return Err(ExchangeError::BadBufferSpan.into());
            }
            d.exchange_download(span)
        })
    }

    /// Bind and register a plain exchange graph for this rank in `slot` (`0..24`).
    pub fn prepare_exchange(
        &mut self,
        slot: u8,
        plan: &ExchangePlan,
        bind: impl FnOnce(&DagBinder<'_>) -> Result<Vec<Node>>,
    ) -> Result<()> {
        self.prepare_exchange_reusing(slot, plan, ExchangeLayout::Plain, |b| Ok((bind(b)?, vec![])))
    }

    /// Bind and register a tiled mixed exchange graph for this rank in `slot` (`0..24`).
    pub fn prepare_tiled_exchange(
        &mut self,
        slot: u8,
        plan: &ExchangePlan,
        bind: impl FnOnce(&DagBinder<'_>) -> Result<Vec<Node>>,
    ) -> Result<()> {
        self.prepare_exchange_reusing(slot, plan, ExchangeLayout::Tiled, |b| Ok((bind(b)?, vec![])))
    }

    /// Bind and register an exchange graph with explicit ordered scratch reuse
    /// and [`ExchangeLayout`] for this rank in `slot` (`0..24`).
    pub fn prepare_exchange_reusing(
        &mut self,
        slot: u8,
        plan: &ExchangePlan,
        layout: ExchangeLayout,
        bind: impl FnOnce(&DagBinder<'_>) -> Result<(Vec<Node>, Vec<Span>)>,
    ) -> Result<()> {
        self.core.idle_connected()?;
        let (binder, data) = self.card()?.exchange_binder()?;
        let (nodes, reuse) = bind(&binder)?;
        let graph = ExchangeGraph {
            plan,
            nodes,
            buffers: data.to_vec(),
            reuse,
            kernels: vec![],
        };
        self.register_bound(slot, &graph, layout)
    }

    /// Register a pre-constructed plain [`ExchangeGraph`] for this rank in `slot`.
    pub fn register(&mut self, slot: u8, graph: &ExchangeGraph<'_>) -> Result<()> {
        self.register_bound(slot, graph, ExchangeLayout::Plain)
    }

    /// Register a pre-constructed tiled [`ExchangeGraph`] for this rank in `slot`.
    pub fn register_tiled(&mut self, slot: u8, graph: &ExchangeGraph<'_>) -> Result<()> {
        self.register_bound(slot, graph, ExchangeLayout::Tiled)
    }

    /// Register a pre-constructed mixed [`ExchangeGraph`] for this rank in `slot`.
    pub fn register_mixed(&mut self, slot: u8, graph: &ExchangeGraph<'_>) -> Result<()> {
        self.register_bound(slot, graph, ExchangeLayout::Mixed)
    }

    fn register_bound(
        &mut self,
        slot: u8,
        graph: &ExchangeGraph<'_>,
        layout: ExchangeLayout,
    ) -> Result<()> {
        self.core
            .register_with(slot, graph, layout, |fab, graph, layout| {
                let build = fab.dag()?.plan_exchange(graph, layout)?;
                fab.dag_mut()?.stage_exchange(build)
            })
    }

    /// Return the 64-bit `schedule_digest` registered in `slot` so multi-process
    /// callers can cross-check schedule agreement over IPC before arming.
    pub fn slot_schedule_digest(&self, slot: u8) -> Result<u64> {
        self.core.idle_connected()?;
        let p = self
            .core
            .slots
            .get(usize::from(slot))
            .and_then(Option::as_ref)
            .ok_or(ExchangeError::BadProgramSlot { slot })?;
        Ok(p.card.digest)
    }

    /// Launch this rank's local NIC programs and wait for all local first monitor arms.
    ///
    /// Supports staggered multi-process execution: faster peers may already have
    /// sent exchange 0's arrivals into `arr[0]` (bounded by `step0.expected_arrivals`).
    pub fn arm(&mut self, slot: u8) -> Result<()> {
        self.core.arm(slot)
    }

    /// Feed this rank's pre-encoded compute windows and verify exact compute and
    /// NIC completion totals.
    pub fn submit(&mut self) -> Result<()> {
        self.submit_report().map(|_| ())
    }

    /// Like [`Self::submit`], returning this rank's structured [`ExchangeRunReport`].
    pub fn submit_report(&mut self) -> Result<ExchangeRunReport> {
        self.core.submit_report()
    }

    /// Equivalent to [`Self::arm`] immediately followed by [`Self::submit`].
    pub fn run(&mut self, slot: u8) -> Result<()> {
        self.run_report(slot).map(|_| ())
    }

    /// Equivalent to [`Self::arm`] immediately followed by [`Self::submit_report`].
    pub fn run_report(&mut self, slot: u8) -> Result<ExchangeRunReport> {
        self.arm(slot)?;
        self.submit_report()
    }

    /// Last compute queue statistics observed on this rank.
    pub fn queue_stats(&self) -> Option<ExchangeQueueStats> {
        self.core.queue_stats
    }

    /// Last [`ExchangeRunReport`] recorded on this rank.
    pub fn last_report(&self) -> Option<&ExchangeRunReport> {
        self.core.last_report.as_ref()
    }

    /// Terminal Section 7.3 abort on this rank. Never reuse QPs or slots after abort.
    pub fn abort(&mut self) -> DrainState {
        self.core.abort()
    }

    /// Release QPs, SCAL, and device descriptors, then verify post-close card health.
    /// Retains mappings until process exit if this rank ended in `NotDrained`.
    pub fn close(mut self) -> Result<()> {
        if self.core.armed.is_some() {
            self.abort();
        }
        self.core.fabric.take().unwrap().disconnect(
            &self.health,
            self.core.failed == Some(DrainState::NotDrained),
        )
    }
}

impl Drop for ExchangeParticipant {
    fn drop(&mut self) {
        if self.core.fabric.is_some()
            && (self.core.armed.is_some() || self.core.active.is_some())
        {
            self.abort();
        }
        if let Some(fab) = self.core.fabric.take()
            && let Err(e) = fab.disconnect(
                &self.health,
                self.core.failed == Some(DrainState::NotDrained),
            )
        {
            eprintln!("exchange participant close failed: {e}");
        }
    }
}

#[cfg(test)]
mod tests;
