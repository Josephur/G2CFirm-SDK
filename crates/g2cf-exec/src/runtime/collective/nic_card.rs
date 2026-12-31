// SPDX-License-Identifier: MIT OR Apache-2.0
//! Multi-card Gaudi 2 Stage-5 host runtime for `eng_g2cf_nic_scale_up` (`G2CF_NET_WTD=1`).
//!
//! Opens each card explicitly by `module_id` via `hlthunk_open_by_module_id`, binds
//! SCAL with `nic-wtd.json` (stock compute + stock PDMA + our scale-up NIC WTD image),
//! maps private SM2 SOBs/monitors (`512..528`, `640..664`), maps ONLY the strictly
//! assigned mutual scale-up NIC ARC DCCMs, and opens our zero-`libibverbs`
//! [`UverbsContext`] on the exact same `core_fd` (sharing ASID 1 HBM/SRAM VAs).
//!
//! Teardown order is guaranteed by Rust struct field drop order:
//! `nic_dccms` -> `uverbs` (closed BEFORE `core_fd`) -> SCAL buffers -> `scal_destroy`
//! -> `hlthunk_close(core_fd)`.

use super::sm2::{
    LiveSm2, SM2_BASE, SM2_INDEX, Sm2Bank, Sm2PoolLayout,
};
pub use super::sm2::{
    G2CF_MON_BASE, G2CF_MON_COUNT, G2CF_NET_MON_BASE, G2CF_NET_MON_COUNT, G2CF_NET_SOB_BASE,
    G2CF_NET_SOB_COUNT, G2CF_SOB_BASE, G2CF_SOB_COUNT, MonitorArmConfig, RetiredMonitorReport,
    compute_edma_fence3_addrs, expected_armed_mon_status, is_mon_status_armed_for_sob,
    is_mon_status_idle,
};
use super::uverbs::{
    CardPortSnapshot, CardSysfs, UverbsContext, validate_hbl_query_port_gaudi2,
    verify_external_port_numbering,
};
use std::ops::{Deref, DerefMut};
use crate::arena::{Arena, SCAL_BARRIER_BYTES, SRAM_BYTES};
use crate::packets::{Ccb, Completion, Direction, Group, Job, Transfer, qman_fence3, qman_nop};
use crate::scal::{
    self, Api, BufferInfo, ClusterInfo, CompletionGroupInfoV3, Handle, PoolInfo, SmInfo,
    SoPoolInfo, StreamInfo,
};
use g2cf_proto::arc_engine::ENGINE_ARC_DCCM_SIZE;
use g2cf_proto::network::{
    self as n,
    prog::{self, PROG_CMD, PROG_CTRL, PROG_DIR, PROG_MARKERS, PROG_RING, PROG_SLOTS},
    topology::HLS2_EXTERNAL_MASK,
    wtd::{self, WTD_CMD, WTD_CTRL, WTD_LEASE, WTD_LOCAL_SLOT, WTD_QMAN, safe_hbm_pool, safe_sram_pool},
};
use g2cf_proto::topology::ArcCore;
use std::collections::BTreeMap;
use std::ffi::{CStr, c_int, c_void};
use std::fs;
use std::path::Path;
use std::ptr::{self, NonNull};
use std::sync::Arc;
use std::sync::atomic::{Ordering, fence};
use std::time::{Duration, Instant};

/// Register SIGINT/SIGTERM handlers that trigger clean RAII card close, and keep
/// them restored across `libscal.so` / `libhl-thunk.so` signal clobbers.
pub fn install_graceful_shutdown() {
    crate::host::stop::install();
    let _ = scal::install_signal_restore_hook(crate::host::stop::install);
}

pub fn check_not_stopped() -> Result<()> {
    if crate::host::stop::requested() {
        return Err("stopped by SIGTERM/SIGINT; closing cards cleanly".into());
    }
    Ok(())
}

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

pub const NIC_WTD_CONFIG: &[u8] = include_bytes!("../../../nic-wtd.json");
pub const NIC_WTD_IMAGE_NAME: &str = "eng_g2cf_nic_scale_up.bin";
/// Pinned SHA-256 of the ARC GCC 16.2 `G2CF_NET_WTD=1` `nic-up` image
/// (includes WQE ring wrap fix `min(wq_size, 256)` verified in QEMU & Ghidra).
pub const NIC_WTD_SHA256: &str =
    "0d277545b286bfbcfdf41c9df0a8555151bbac84eedbc8cd1d12efcb60751792";
/// Pinned SHA-256 of the opt-in ARC GCC 16.2 `G2CF_NET_WTD=1 G2CF_NET_WTD_PROG=1`
/// `nic-up` resident-program image (`CAP_WTD_PROG`, `caps=0x147`).
pub const NIC_PROG_SHA256: &str =
    "03bfe56d17411359fa58b5f646ec73fe1a7285aab46b94f96a8fa783cc9234a7";

const CCB_BYTES: u64 = 64 << 10;
const STAGING_BYTES: u64 = 8 << 20;
const SHARED_BYTES: u64 = 1 << 20;
pub(super) const SHARED_BYTES_UNIFIED_NET: u64 = 2 << 20;
const COMPUTE_INDEX: u32 = 1;

const PROT_READ: c_int = 1;
const PROT_WRITE: c_int = 2;
const MAP_SHARED: c_int = 1;

unsafe extern "C" {
    fn mmap(
        addr: *mut c_void,
        length: usize,
        prot: c_int,
        flags: c_int,
        fd: c_int,
        offset: i64,
    ) -> *mut c_void;
    fn munmap(addr: *mut c_void, length: usize) -> c_int;
}

/// Identifies which importer PDMA stream owns an in-flight PCIe P2P transfer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum P2pStreamKind {
    /// `pdma_tx0` (`Direction::HostToDevice`: peer BAR4 -> local HBM/SRAM).
    ReadTx,
    /// `pdma_rx0` (`Direction::DeviceToHost`: local HBM/SRAM -> peer BAR4).
    WriteRx,
}

impl P2pStreamKind {
    pub fn name(self) -> &'static str {
        match self {
            Self::ReadTx => "pdma_tx0",
            Self::WriteRx => "pdma_rx0",
        }
    }
}

/// Typed error for PCIe P2P PDMA operations.
///
/// Strictly separates pre-submission validation/encoding failures (`PreSubmit`,
/// guaranteed 0 commands submitted to hardware) from EVERY error at or after
/// `scal_stream_submit` is entered (`PostSubmit`: submit error, 2 s timeout,
/// wait error, or `cg_get_info` error — DMA may still be active!).
#[derive(Debug)]
pub enum PdmaP2pError {
    /// Failure strictly BEFORE `scal_stream_submit` was entered (0 in-flight DMA).
    PreSubmit(String),
    /// Any failure AT OR AFTER `scal_stream_submit` began (submit failure, 2 s timeout,
    /// non-timeout wait error, or `cg_get_info` error). Caller MUST issue ZERO further
    /// commands and MUST NOT unmap/free/close unless the completion counter later
    /// proves retirement.
    PostSubmit {
        stream: P2pStreamKind,
        target: u64,
        reason: String,
    },
}

impl std::fmt::Display for PdmaP2pError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::PreSubmit(s) => f.write_str(s),
            Self::PostSubmit { reason, .. } => f.write_str(reason),
        }
    }
}

impl std::error::Error for PdmaP2pError {}

fn check(action: &str, status: i32) -> Result<()> {
    if status == scal::SCAL_SUCCESS {
        Ok(())
    } else {
        Err(format!("{action} returned {status}").into())
    }
}

fn sha256_file(path: &Path) -> Result<String> {
    let out = crate::host::output("sha256sum", &[path.as_os_str()])?;
    if !out.success {
        return Err(format!("sha256sum failed for {}", path.display()).into());
    }
    let hex = std::str::from_utf8(&out.stdout)?
        .split_whitespace()
        .next()
        .ok_or("empty sha256sum output")?
        .to_owned();
    Ok(hex)
}

/// Load `libscal.so` + `libhl-thunk.so`, verify that both are accepted 1.24.2
/// builds as every other session does, and prove ZERO `libSynapse.so`,
/// ZERO `libibverbs.so`, ZERO `libhbl.so`, ZERO `libhccl.so`.
pub fn load_verified_api() -> Result<Arc<Api>> {
    let api = Api::load()?;
    let maps = fs::read_to_string("/proc/self/maps")?;
    for forbidden in ["libSynapse.so", "libibverbs.so", "libhbl.so", "libhccl.so"] {
        if maps.contains(forbidden) {
            return Err(format!("forbidden library mapped in process: {forbidden}").into());
        }
    }
    super::super::check_builds(&api, &maps)?;
    #[allow(clippy::arc_with_non_send_sync)]
    Ok(Arc::new(api))
}

/// Verify `SCAL_CFG_OVERRIDE_PATH` (`nic-wtd.json`) and `HABANA_SCAL_BIN_PATH`
/// (`eng_g2cf_nic_scale_up.bin` pinned digest + stock symlinks only) without opening hardware.
pub fn verify_wtd_environment(override_sha256: Option<&str>) -> Result<()> {
    let expected_sha = override_sha256.unwrap_or(NIC_WTD_SHA256);
    if crate::host::library_env("HABANA_SCAL_DEBUG_BIN_PATH").is_some() {
        return Err("HABANA_SCAL_DEBUG_BIN_PATH must be unset".into());
    }
    let cfg_path = crate::host::library_env("SCAL_CFG_OVERRIDE_PATH")
        .ok_or("set SCAL_CFG_OVERRIDE_PATH to nic-wtd.json")?;
    let cfg_bytes = fs::read(&cfg_path)?;
    super::ownership::validate_session_ownership(
        super::ownership::SessionPolicy::multi_card_exchange(2, false),
        Some(&cfg_bytes),
    )?;
    if cfg_bytes != NIC_WTD_CONFIG {
        return Err(format!(
            "SCAL_CFG_OVERRIDE_PATH {} does not match nic-wtd.json",
            Path::new(&cfg_path).display()
        )
        .into());
    }
    let bin_dir_os = crate::host::library_env("HABANA_SCAL_BIN_PATH")
        .ok_or("HABANA_SCAL_BIN_PATH must be set")?;
    let bin_dir = Path::new(&bin_dir_os);
    if !bin_dir.is_absolute() || bin_dir.to_string_lossy().contains(';') {
        return Err("HABANA_SCAL_BIN_PATH must be one absolute directory".into());
    }
    let img_path = bin_dir.join(NIC_WTD_IMAGE_NAME);
    if !fs::symlink_metadata(&img_path)?.is_file() {
        return Err(format!("missing private image file {}", img_path.display()).into());
    }
    let got_sha = sha256_file(&img_path)?;
    if got_sha != expected_sha {
        return Err(format!(
            "unexpected {NIC_WTD_IMAGE_NAME} SHA-256 {got_sha}, expected {expected_sha}"
        )
        .into());
    }
    let stock_root = Path::new("/opt/habanalabs/engines_fw");
    for entry in fs::read_dir(bin_dir)? {
        let entry = entry?;
        let fname = entry.file_name();
        if fname == NIC_WTD_IMAGE_NAME {
            continue;
        }
        if !entry.file_type()?.is_symlink() || fs::read_link(entry.path())? != stock_root.join(&fname)
        {
            return Err(format!(
                "unexpected file in HABANA_SCAL_BIN_PATH: {}",
                entry.path().display()
            )
            .into());
        }
    }
    Ok(())
}

/// Verify `SCAL_CFG_OVERRIDE_PATH` (`compute-net.json`) and `HABANA_SCAL_BIN_PATH`
/// (`eng_g2cf_nic_scale_up.bin` pinned `nic-up-prog` digest + stock symlinks only)
/// without opening hardware, enforcing exclusive exchange ownership (refusing helper
/// roles on NIC ARCs and custom `network_edma_0`/collective schedulers).
pub fn verify_prog_environment_for_cards(
    card_count: usize,
    override_sha256: Option<&str>,
) -> Result<()> {
    let expected_sha = override_sha256.unwrap_or(NIC_PROG_SHA256);
    if crate::host::library_env("HABANA_SCAL_DEBUG_BIN_PATH").is_some() {
        return Err("HABANA_SCAL_DEBUG_BIN_PATH must be unset".into());
    }
    let cfg_path = crate::host::library_env("SCAL_CFG_OVERRIDE_PATH")
        .ok_or("set SCAL_CFG_OVERRIDE_PATH to compute-net.json")?;
    let cfg_bytes = fs::read(&cfg_path)?;
    super::ownership::validate_session_ownership(
        super::ownership::SessionPolicy {
            card_count,
            exchanges_enabled: true,
            helper_nic_requested: false,
            network_edma_local_copy_requested: false,
            require_unified_net_pools: true,
        },
        Some(&cfg_bytes),
    )?;
    if cfg_bytes != super::ownership::COMPUTE_NET_CONFIG {
        return Err(format!(
            "SCAL_CFG_OVERRIDE_PATH {} does not match compute-net.json",
            Path::new(&cfg_path).display()
        )
        .into());
    }
    let bin_dir_os = crate::host::library_env("HABANA_SCAL_BIN_PATH")
        .ok_or("HABANA_SCAL_BIN_PATH must be set")?;
    let bin_dir = Path::new(&bin_dir_os);
    if !bin_dir.is_absolute() || bin_dir.to_string_lossy().contains(';') {
        return Err("HABANA_SCAL_BIN_PATH must be one absolute directory".into());
    }
    let img_path = bin_dir.join(NIC_WTD_IMAGE_NAME);
    if !fs::symlink_metadata(&img_path)?.is_file() {
        return Err(format!("missing private image file {}", img_path.display()).into());
    }
    let got_sha = sha256_file(&img_path)?;
    if got_sha != expected_sha {
        return Err(format!(
            "unexpected {NIC_WTD_IMAGE_NAME} SHA-256 {got_sha}, expected {expected_sha}"
        )
        .into());
    }
    let stock_root = Path::new("/opt/habanalabs/engines_fw");
    for entry in fs::read_dir(bin_dir)? {
        let entry = entry?;
        let fname = entry.file_name();
        if fname == NIC_WTD_IMAGE_NAME {
            continue;
        }
        if !entry.file_type()?.is_symlink() || fs::read_link(entry.path())? != stock_root.join(&fname)
        {
            return Err(format!(
                "unexpected file in HABANA_SCAL_BIN_PATH: {}",
                entry.path().display()
            )
            .into());
        }
    }
    Ok(())
}

/// Verified SCAL override selection for a joined multi-card exchange session.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::runtime) struct JoinedImages {
    /// `true` when `eng_g2cf_mme` (Compact/Reports or SRAM-B) is selected (`mme-sram-net*.json`).
    pub compact: bool,
    /// `true` when the staged `eng_g2cf_mme.bin` matches the pinned SRAM-B image (`caps = 0x7fff`).
    pub sram_b: bool,
    /// `true` when `hbm_shared` is raised to `224 MiB` in `ARC_REGION5_HBM1` (`*-wide.json`).
    pub wide: bool,
}

/// Inspect raw SCAL override bytes for joined exchange session eligibility without opening hardware.
pub(in crate::runtime) fn classify_joined_override(
    card_count: usize,
    cfg: &[u8],
) -> Result<JoinedImages> {
    use super::ownership::{
        COMPUTE_NET_CONFIG, COMPUTE_NET_WIDE_CONFIG, MME_SRAM_NET_CONFIG, MME_SRAM_NET_WIDE_CONFIG,
        SessionPolicy, validate_session_ownership,
    };
    validate_session_ownership(SessionPolicy::multi_card_exchange(card_count, true), Some(cfg))?;
    if cfg == COMPUTE_NET_CONFIG {
        Ok(JoinedImages {
            compact: false,
            sram_b: false,
            wide: false,
        })
    } else if cfg == COMPUTE_NET_WIDE_CONFIG {
        Ok(JoinedImages {
            compact: false,
            sram_b: false,
            wide: true,
        })
    } else if cfg == MME_SRAM_NET_CONFIG {
        Ok(JoinedImages {
            compact: true,
            sram_b: false,
            wide: false,
        })
    } else if cfg == MME_SRAM_NET_WIDE_CONFIG {
        Ok(JoinedImages {
            compact: true,
            sram_b: false,
            wide: true,
        })
    } else {
        Err(
            "joined sessions require compute-net.json, compute-net-wide.json, mme-sram-net.json, or mme-sram-net-wide.json"
                .into(),
        )
    }
}

/// Pinned `eng_g2cf_mme.bin` digests admitted for compact joined exchange sessions.
pub(in crate::runtime) const JOINED_MME_DIGESTS: &[&str] = &[
    crate::runtime::MME_REPORTS_DEFAULT,
    crate::runtime::MME_SRAM_B,
];

/// Map a verified joined MME image digest to whether it selects the SRAM-B image.
pub(in crate::runtime) fn joined_mme_is_sram_b(digest: &str) -> Result<bool> {
    if digest == crate::runtime::MME_REPORTS_DEFAULT {
        Ok(false)
    } else if digest == crate::runtime::MME_SRAM_B {
        Ok(true)
    } else {
        Err(format!("unsupported joined MME image digest {digest}").into())
    }
}

/// Joined sessions accept the pinned 128 MiB and 224 MiB wide variants of
/// `compute-net` (stock compute) and `mme-sram-net` (Compact/Reports or SRAM-B MME).
/// Standalone network probes retain their stock compute requirement.
pub(in crate::runtime) fn verify_joined_images(card_count: usize) -> Result<JoinedImages> {
    let cfg = crate::runtime::read_override()?.ok_or("missing exchange SCAL override")?;
    joined_images(card_count, &cfg)
}

fn joined_images(card_count: usize, cfg: &[u8]) -> Result<JoinedImages> {
    let mut joined = classify_joined_override(card_count, cfg)?;
    let nic: crate::runtime::ImagePin = (NIC_WTD_IMAGE_NAME, &[NIC_PROG_SHA256]);
    let mme: crate::runtime::ImagePin = ("eng_g2cf_mme.bin", JOINED_MME_DIGESTS);
    let pins = [nic, mme];
    let matched =
        crate::runtime::check_images_matched(cfg, &pins[..1 + usize::from(joined.compact)])?;
    if joined.compact {
        joined.sram_b = joined_mme_is_sram_b(matched[1])?;
    }
    Ok(joined)
}

/// Single-card convenience wrapper for [`verify_prog_environment_for_cards`].
pub fn verify_prog_environment(override_sha256: Option<&str>) -> Result<()> {
    verify_prog_environment_for_cards(1, override_sha256)
}

// ---------- Allowlisted Scale-Up NIC ARC DCCM mapping ----------

/// Direct volatile access to ONE assigned scale-up NIC ARC's 32 KiB DCCM, restricted
/// strictly to the documented `G2N1` + `WTD` ABI offsets.
pub struct NicDccmMap {
    base: NonNull<u32>,
    length: usize,
    pub hw_port: u8,
    pub arc_id: u32,
}

impl NicDccmMap {
    fn open(api: &Api, fd: c_int, hw_port: u8) -> Result<Self> {
        if usize::from(hw_port) >= n::MAX_PORTS || HLS2_EXTERNAL_MASK & (1u32 << hw_port) != 0 {
            return Err(format!("refusing NIC DCCM map for invalid/external port {hw_port}").into());
        }
        let arc_id = 45 + u32::from(hw_port);
        let core = ArcCore::new(arc_id).map_err(|e| format!("bad NIC ARC {arc_id}: {e:?}"))?;
        let expected = core.mapping_bytes();
        if expected != ENGINE_ARC_DCCM_SIZE {
            return Err(format!("unexpected NIC DCCM size {expected}").into());
        }
        let mut length = 0u32;
        let mut handle = 0u64;
        // SAFETY: live device fd and validated NIC ARC DCCM CFG base.
        let rc = unsafe { (api.hlthunk_get_hw_block)(fd, core.dccm(), &mut length, &mut handle) };
        check("hlthunk_get_hw_block(nic_dccm)", rc)?;
        if length != expected || handle == 0 || !handle.is_multiple_of(4096) {
            return Err(format!("unexpected NIC DCCM block len={length} handle={handle:#x}").into());
        }
        let off = i64::try_from(handle)?;
        // SAFETY: validated offset and full 32 KiB DCCM length on live device fd.
        let addr = unsafe {
            mmap(
                ptr::null_mut(),
                length as usize,
                PROT_READ | PROT_WRITE,
                MAP_SHARED,
                fd,
                off,
            )
        };
        if addr as usize == usize::MAX {
            return Err(crate::host::last_os_error().into());
        }
        let Some(base) = NonNull::new(addr.cast::<u32>()) else {
            // SAFETY: valid mmap result.
            unsafe { munmap(addr, length as usize) };
            return Err("null NIC DCCM mapping".into());
        };
        Ok(Self {
            base,
            length: length as usize,
            hw_port,
            arc_id,
        })
    }

    fn read_words<const N: usize>(&self, offset: u32) -> [u32; N] {
        assert!(offset.is_multiple_of(4) && (offset as usize) + N * 4 <= self.length);
        core::array::from_fn(|i| unsafe {
            self.base
                .as_ptr()
                .byte_add(offset as usize + i * 4)
                .read_volatile()
        })
    }

    fn write_words(&self, offset: u32, words: &[u32]) {
        assert!(offset.is_multiple_of(4) && (offset as usize) + words.len() * 4 <= self.length);
        for (i, &w) in words.iter().enumerate() {
            unsafe {
                self.base
                    .as_ptr()
                    .byte_add(offset as usize + i * 4)
                    .write_volatile(w);
            }
        }
    }

    fn publish_word(&self, offset: u32, value: u32) {
        assert!(offset.is_multiple_of(4) && (offset as usize) + 4 <= self.length);
        // sfence + SeqCst orders all prior DCCM writes before doorbell publication.
        crate::host::sfence();
        fence(Ordering::SeqCst);
        unsafe {
            self.base
                .as_ptr()
                .byte_add(offset as usize)
                .write_volatile(value);
        }
    }

    pub fn read_ctrl(&self) -> n::Ctrl {
        let w = self.read_words::<32>(n::CTRL);
        // SAFETY: `n::Ctrl` is repr(C) 32 x u32 = 128 B with no invalid bit patterns.
        unsafe { std::mem::transmute::<[u32; 32], n::Ctrl>(w) }
    }

    /// Targeted 1-word BAR0 UC read of `Ctrl.fault` (avoids 31 unnecessary UC reads on hot poll).
    pub fn read_ctrl_fault(&self) -> u32 {
        const FAULT_OFF: u32 = core::mem::offset_of!(n::Ctrl, fault) as u32;
        self.read_words::<1>(n::CTRL + FAULT_OFF)[0]
    }

    /// Targeted 2-word BAR0 UC read of `(Ctrl.state, Ctrl.fault)` (avoids 30 unnecessary UC reads on hot poll).
    pub fn read_ctrl_status(&self) -> (u32, u32) {
        const STATE_OFF: u32 = core::mem::offset_of!(n::Ctrl, state) as u32;
        const FAULT_OFF: u32 = core::mem::offset_of!(n::Ctrl, fault) as u32;
        const { assert!(FAULT_OFF == STATE_OFF + 4) };
        let w = self.read_words::<2>(n::CTRL + STATE_OFF);
        (w[0], w[1])
    }

    pub fn read_wtd_ctrl(&self) -> wtd::WtdCtrl {
        let w = self.read_words::<16>(WTD_CTRL);
        // SAFETY: `WtdCtrl` is repr(C) 16 x u32 = 64 B.
        unsafe { std::mem::transmute::<[u32; 16], wtd::WtdCtrl>(w) }
    }

    /// Targeted 1-word BAR0 UC read of `WtdCtrl.complete` (avoids 15 unnecessary UC reads on hot poll).
    pub fn read_wtd_complete(&self) -> u32 {
        const COMPLETE_OFF: u32 = core::mem::offset_of!(wtd::WtdCtrl, complete) as u32;
        self.read_words::<1>(WTD_CTRL + COMPLETE_OFF)[0]
    }

    pub fn read_owner(&self) -> n::Owner {
        let w = self.read_words::<32>(n::OWNER);
        unsafe { std::mem::transmute::<[u32; 32], n::Owner>(w) }
    }

    pub fn read_wtd_lease(&self) -> wtd::WtdLease {
        let w = self.read_words::<32>(WTD_LEASE);
        unsafe { std::mem::transmute::<[u32; 32], wtd::WtdLease>(w) }
    }

    pub fn read_local_slot(&self) -> u32 {
        self.read_words::<1>(WTD_LOCAL_SLOT)[0]
    }

    pub fn read_qman_words<const N: usize>(&self) -> [u32; N] {
        self.read_words::<N>(WTD_QMAN)
    }

    pub fn write_owner(&self, owner: n::Owner) {
        let w: [u32; 32] = unsafe { std::mem::transmute(owner) };
        self.write_words(n::OWNER, &w);
    }

    pub fn write_wtd_lease(&self, lease: wtd::WtdLease) {
        let w: [u32; 32] = unsafe { std::mem::transmute(lease) };
        self.write_words(WTD_LEASE, &w);
    }

    pub fn write_wtd_cmd(&self, cmd: wtd::WtdCmd) {
        let w: [u32; 16] = unsafe { std::mem::transmute(cmd) };
        self.write_words(WTD_CMD, &w);
    }

    pub fn write_mode(&self, mode: u32) {
        self.write_words(n::CTRL + 32, &[mode]);
    }

    pub fn publish_bind(&self, cookie: u32) {
        self.publish_word(n::CTRL + 36, cookie);
    }

    pub fn publish_wtd_arm(&self, seq: u32) {
        self.publish_word(WTD_CTRL, seq);
    }

    pub fn read_prog_ctrl(&self) -> prog::ProgCtrl {
        let w = self.read_words::<16>(PROG_CTRL);
        // SAFETY: `ProgCtrl` is repr(C) 16 x u32 = 64 B.
        unsafe { std::mem::transmute::<[u32; 16], prog::ProgCtrl>(w) }
    }

    /// Targeted 5-word BAR0 UC read of `(arm, complete, state, pulses)` for pre-launch
    /// idle verification (avoids 11 unnecessary UC reads per port vs `read_prog_ctrl`).
    pub fn read_prog_idle_snapshot(&self) -> (u32, u32, u32, u64) {
        const ARM_OFF: u32 = core::mem::offset_of!(prog::ProgCtrl, arm) as u32;
        const COMPLETE_OFF: u32 = core::mem::offset_of!(prog::ProgCtrl, complete) as u32;
        const PULSES_LO_OFF: u32 = core::mem::offset_of!(prog::ProgCtrl, pulses_lo) as u32;
        const PULSES_HI_OFF: u32 = core::mem::offset_of!(prog::ProgCtrl, pulses_hi) as u32;
        const STATE_OFF: u32 = core::mem::offset_of!(prog::ProgCtrl, state) as u32;
        const {
            assert!(ARM_OFF == 0);
            assert!(COMPLETE_OFF == 8);
            assert!(PULSES_HI_OFF == PULSES_LO_OFF + 4);
            assert!(STATE_OFF == 52);
        };
        let arm = self.read_words::<1>(PROG_CTRL + ARM_OFF)[0];
        let complete = self.read_words::<1>(PROG_CTRL + COMPLETE_OFF)[0];
        let pulses = self.read_words::<2>(PROG_CTRL + PULSES_LO_OFF);
        let state = self.read_words::<1>(PROG_CTRL + STATE_OFF)[0];
        (arm, complete, state, (pulses[0] as u64) | ((pulses[1] as u64) << 32))
    }

    /// Targeted 2-word BAR0 UC read of `(issued, state)` for `arm()` first-arm polling
    /// (avoids 14 unnecessary UC reads per port per poll vs `read_prog_ctrl`).
    /// Reads `issued` before `state` to match firmware publication order (`state = RUNNING`
    /// precedes `issued = seq`).
    pub fn read_prog_run_status(&self) -> (u32, u32) {
        const ISSUED_OFF: u32 = core::mem::offset_of!(prog::ProgCtrl, issued) as u32;
        const STATE_OFF: u32 = core::mem::offset_of!(prog::ProgCtrl, state) as u32;
        const {
            assert!(ISSUED_OFF == 4);
            assert!(STATE_OFF == 52);
        };
        let issued = self.read_words::<1>(PROG_CTRL + ISSUED_OFF)[0];
        let state = self.read_words::<1>(PROG_CTRL + STATE_OFF)[0];
        (issued, state)
    }

    /// Targeted 4-word BAR0 UC read of `(issued, active_prog, active_gen, state)` for
    /// pre-submit armed verification (avoids 12 unnecessary UC reads per port vs `read_prog_ctrl`).
    pub fn read_prog_armed_status(&self) -> (u32, u32, u32, u32) {
        const ISSUED_OFF: u32 = core::mem::offset_of!(prog::ProgCtrl, issued) as u32;
        const ACTIVE_PROG_OFF: u32 = core::mem::offset_of!(prog::ProgCtrl, active_prog) as u32;
        const ACTIVE_GEN_OFF: u32 = core::mem::offset_of!(prog::ProgCtrl, active_gen) as u32;
        const STATE_OFF: u32 = core::mem::offset_of!(prog::ProgCtrl, state) as u32;
        const {
            assert!(ISSUED_OFF == 4);
            assert!(ACTIVE_GEN_OFF == ACTIVE_PROG_OFF + 4);
            assert!(STATE_OFF == 52);
        };
        let issued = self.read_words::<1>(PROG_CTRL + ISSUED_OFF)[0];
        let active = self.read_words::<2>(PROG_CTRL + ACTIVE_PROG_OFF);
        let state = self.read_words::<1>(PROG_CTRL + STATE_OFF)[0];
        (issued, active[0], active[1], state)
    }

    /// Targeted 2-word BAR0 UC read of `(complete, state)` for post-drain idle polling
    /// (avoids 14 unnecessary UC reads per port per poll vs `read_prog_ctrl`).
    /// Reads `complete` before `state` to match firmware completion order (`state = IDLE`
    /// precedes `complete = seq`).
    pub fn read_prog_done_status(&self) -> (u32, u32) {
        const COMPLETE_OFF: u32 = core::mem::offset_of!(prog::ProgCtrl, complete) as u32;
        const STATE_OFF: u32 = core::mem::offset_of!(prog::ProgCtrl, state) as u32;
        const {
            assert!(COMPLETE_OFF == 8);
            assert!(STATE_OFF == 52);
        };
        let complete = self.read_words::<1>(PROG_CTRL + COMPLETE_OFF)[0];
        let state = self.read_words::<1>(PROG_CTRL + STATE_OFF)[0];
        (complete, state)
    }

    /// Targeted 3-word BAR0 UC read of `(completed_exchanges, pulses)` after `complete == seq`
    /// and `state == PROG_STATE_IDLE` (avoids 13 unnecessary UC reads per port vs `read_prog_ctrl`).
    pub fn read_prog_completion_counts(&self) -> (u32, u64) {
        const COMPLETED_OFF: u32 =
            core::mem::offset_of!(prog::ProgCtrl, completed_exchanges) as u32;
        const PULSES_LO_OFF: u32 = core::mem::offset_of!(prog::ProgCtrl, pulses_lo) as u32;
        const PULSES_HI_OFF: u32 = core::mem::offset_of!(prog::ProgCtrl, pulses_hi) as u32;
        const {
            assert!(COMPLETED_OFF == 24);
            assert!(PULSES_HI_OFF == PULSES_LO_OFF + 4);
        };
        let completed = self.read_words::<1>(PROG_CTRL + COMPLETED_OFF)[0];
        let pulses = self.read_words::<2>(PROG_CTRL + PULSES_LO_OFF);
        (completed, (pulses[0] as u64) | ((pulses[1] as u64) << 32))
    }

    pub fn read_prog_dir_entry(&self, prog_id: u32) -> prog::ProgDirEntry {
        assert!(prog_id < PROG_SLOTS);
        let w = self.read_words::<8>(PROG_DIR + prog_id * 32);
        // SAFETY: `ProgDirEntry` is repr(C) 8 x u32 = 32 B.
        unsafe { std::mem::transmute::<[u32; 8], prog::ProgDirEntry>(w) }
    }

    /// Targeted 2-word BAR0 UC read of `(prog_gen, valid)` for steady-state directory checks
    /// on a resident slot whose full 8-word entry was already verified since registration
    /// (avoids 6 unnecessary UC reads per port vs `read_prog_dir_entry`).
    pub fn read_prog_dir_header(&self, prog_id: u32) -> (u32, u32) {
        assert!(prog_id < PROG_SLOTS);
        const GEN_OFF: u32 = core::mem::offset_of!(prog::ProgDirEntry, prog_gen) as u32;
        const VALID_OFF: u32 = core::mem::offset_of!(prog::ProgDirEntry, valid) as u32;
        const {
            assert!(GEN_OFF == 0);
            assert!(VALID_OFF == GEN_OFF + 4);
            assert!(core::mem::size_of::<prog::ProgDirEntry>() == 32);
        };
        let w = self.read_words::<2>(PROG_DIR + prog_id * 32 + GEN_OFF);
        (w[0], w[1])
    }

    pub fn read_prog_markers(&self) -> [u32; 8] {
        self.read_words::<8>(PROG_MARKERS)
    }

    pub fn read_prog_ring(&self) -> [[u32; 32]; 8] {
        let mut ring = [[0u32; 32]; 8];
        for (slot, dst) in ring.iter_mut().enumerate() {
            *dst = self.read_words::<32>(PROG_RING + (slot as u32) * 128);
        }
        ring
    }

    pub fn write_prog_cmd(&self, cmd: prog::ProgCmd) {
        let w: [u32; 16] = unsafe { std::mem::transmute(cmd) };
        self.write_words(PROG_CMD, &w);
    }

    pub fn publish_prog_arm(&self, seq: u32) {
        self.publish_word(PROG_CTRL, seq);
    }
}

impl Drop for NicDccmMap {
    fn drop(&mut self) {
        // SAFETY: sole owner of this 32 KiB NIC DCCM mapping.
        let _ = unsafe { munmap(self.base.as_ptr().cast(), self.length) };
    }
}

// ---------- Per-card SCAL stream & SM2 helpers ----------

struct CardAlloc {
    handle: Handle,
    info: BufferInfo,
    bytes: u64,
}

struct CardStream {
    stream: Handle,
    cg: Handle,
    ring: CardAlloc,
    info: StreamInfo,
    state: CompletionGroupInfoV3,
    /// Monotonic CG counter tracking all published (including back-to-back queued)
    /// submissions so back-to-back `publish()` calls receive distinct increasing targets.
    published_target: u64,
}

impl CardStream {
    fn bind(core: &mut CardCore, name: &CStr, group: &CStr, index: u32) -> Result<Self> {
        let stream = core.find(name, core.api.scal_get_stream_handle_by_name)?;
        let cg = core.find(group, core.api.scal_get_completion_group_handle_by_name)?;
        let mut align = 0u32;
        check("CCB alignment", unsafe {
            (core.api.scal_stream_get_commands_buffer_alignment)(stream, &mut align)
        })?;
        if !align.is_power_of_two() || u64::from(align) > CCB_BYTES {
            return Err("invalid CCB alignment".into());
        }
        let ring = core.allocate(c"host_shared", CCB_BYTES, CCB_BYTES)?;
        let mut info = StreamInfo::default();
        let mut state = CompletionGroupInfoV3::default();
        unsafe {
            check(
                "bind CCB",
                (core.api.scal_stream_set_commands_buffer)(stream, ring.handle),
            )?;
            check(
                "stream info",
                (core.api.scal_stream_get_info)(stream, &mut info),
            )?;
            check(
                "completion info",
                (core.api.scal_completion_group_get_infoV3)(cg, &mut state),
            )?;
        }
        if info.index != index || state.index_in_scheduler != index {
            return Err(format!("stream {name:?} index mismatch").into());
        }
        let published_target = state.current_value;
        Ok(Self {
            stream,
            cg,
            ring,
            info,
            state,
            published_target,
        })
    }

    fn builder(&self) -> Result<Ccb> {
        Ok(Ccb::new(
            self.info.current_pi,
            self.info.command_alignment,
            self.info.submission_alignment,
        )?)
    }

    fn completion(&self) -> Completion {
        Completion {
            index: self.state.index_in_scheduler,
            tdr: self.state.tdr_enabled != 0,
            force_order_inc: if self.state.force_order != 0 {
                self.state.force_order_inc_value
            } else {
                0
            },
        }
    }

    /// Publish CCB words without waiting yet; returns the expected CG target counter.
    fn publish(&mut self, api: &Api, ccb: Ccb, increments: u32) -> Result<u64> {
        let words = ccb.finish()?;
        let bytes = std::mem::size_of_val(words.as_slice());
        let align = self.info.submission_alignment;
        if bytes == 0
            || bytes > CCB_BYTES as usize - 256
            || !bytes.is_multiple_of(align as usize)
        {
            return Err("invalid CCB size".into());
        }
        let target = self
            .published_target
            .max(self.state.current_value)
            .checked_add(u64::from(increments))
            .ok_or("CG target overflow")?;
        let offset = self.info.current_pi as usize % CCB_BYTES as usize;
        let first = (CCB_BYTES as usize - offset).min(bytes);
        let next = self.info.current_pi.wrapping_add(bytes as u32);
        let ring = self.ring.info.host_address.cast::<u8>();
        let src = words.as_ptr().cast::<u8>();
        unsafe {
            ptr::copy_nonoverlapping(src, ring.add(offset), first);
            ptr::copy_nonoverlapping(src.add(first), ring, bytes - first);
        }
        fence(Ordering::SeqCst);
        check("scal_stream_submit", unsafe {
            (api.scal_stream_submit)(self.stream, next, align)
        })?;
        self.info.current_pi = next;
        self.published_target = target;
        Ok(target)
    }

    /// Bounded poll/wait for `target`. Returns `Ok(true)` if retired, `Ok(false)` on timeout.
    /// Gives up as soon as SIGINT/SIGTERM arrives; a drain must use [`Self::wait_draining`].
    fn wait_bounded(&mut self, api: &Api, target: u64, timeout: Duration) -> Result<bool> {
        self.wait_until(api, target, timeout, true)
    }

    /// Like [`Self::wait_bounded`], but keeps waiting after SIGINT/SIGTERM. The stop
    /// request is often the reason for the drain, so it must not end the drain early.
    fn wait_draining(&mut self, api: &Api, target: u64, timeout: Duration) -> Result<bool> {
        self.wait_until(api, target, timeout, false)
    }

    fn wait_until(
        &mut self,
        api: &Api,
        target: u64,
        timeout: Duration,
        end_on_stop: bool,
    ) -> Result<bool> {
        let start = Instant::now();
        loop {
            if end_on_stop {
                check_not_stopped()?;
            }
            let rc = unsafe { (api.scal_completion_group_wait)(self.cg, target, 0) };
            if rc == scal::SCAL_SUCCESS {
                let mut cur = CompletionGroupInfoV3::default();
                check("cg_get_info", unsafe {
                    (api.scal_completion_group_get_infoV3)(self.cg, &mut cur)
                })?;
                if cur.current_value >= target {
                    fence(Ordering::SeqCst);
                    self.state = cur;
                    return Ok(true);
                }
            } else if rc != scal::SCAL_TIMED_OUT {
                return Err(format!("scal_completion_group_wait returned {rc}").into());
            }
            if start.elapsed() >= timeout {
                return Ok(false);
            }
            std::hint::spin_loop();
        }
    }

    /// Publish a PCIe P2P CCB, strictly separating pre-submit encoding/validation
    /// errors (`PreSubmit`) from any failure at or after `scal_stream_submit`
    /// begins (`PostSubmit`).
    fn publish_p2p(
        &mut self,
        api: &Api,
        ccb: Ccb,
        increments: u32,
        stream_kind: P2pStreamKind,
    ) -> std::result::Result<u64, PdmaP2pError> {
        let words = ccb
            .finish()
            .map_err(|e| PdmaP2pError::PreSubmit(e.to_string()))?;
        let bytes = std::mem::size_of_val(words.as_slice());
        let align = self.info.submission_alignment;
        if bytes == 0
            || bytes > CCB_BYTES as usize - 256
            || !bytes.is_multiple_of(align as usize)
        {
            return Err(PdmaP2pError::PreSubmit("invalid CCB size".into()));
        }
        let target = self
            .published_target
            .max(self.state.current_value)
            .checked_add(u64::from(increments))
            .ok_or_else(|| PdmaP2pError::PreSubmit("CG target overflow".into()))?;
        let offset = self.info.current_pi as usize % CCB_BYTES as usize;
        let first = (CCB_BYTES as usize - offset).min(bytes);
        let next = self.info.current_pi.wrapping_add(bytes as u32);
        let ring = self.ring.info.host_address.cast::<u8>();
        let src = words.as_ptr().cast::<u8>();
        unsafe {
            ptr::copy_nonoverlapping(src, ring.add(offset), first);
            ptr::copy_nonoverlapping(src.add(first), ring, bytes - first);
        }
        fence(Ordering::SeqCst);
        // Point of no return: once `scal_stream_submit` is entered, any error is PostSubmit.
        let rc = unsafe { (api.scal_stream_submit)(self.stream, next, align) };
        if rc != scal::SCAL_SUCCESS {
            return Err(PdmaP2pError::PostSubmit {
                stream: stream_kind,
                target,
                reason: format!(
                    "{} scal_stream_submit returned {rc} (target={target})",
                    stream_kind.name()
                ),
            });
        }
        self.info.current_pi = next;
        self.published_target = target;
        Ok(target)
    }

    /// Read-only single check of the completion counter (issues ZERO commands,
    /// never checks `STOP_REQUESTED`). Returns `Ok(true)` iff `current_value >= target`.
    fn poll_completion_once(&mut self, api: &Api, target: u64) -> std::result::Result<bool, String> {
        let rc = unsafe { (api.scal_completion_group_wait)(self.cg, target, 0) };
        if rc == scal::SCAL_SUCCESS {
            let mut cur = CompletionGroupInfoV3::default();
            let info_rc = unsafe { (api.scal_completion_group_get_infoV3)(self.cg, &mut cur) };
            if info_rc != scal::SCAL_SUCCESS {
                return Err(format!("scal_completion_group_get_infoV3 returned {info_rc}"));
            }
            if cur.current_value >= target {
                fence(Ordering::SeqCst);
                self.state = cur;
                return Ok(true);
            }
            Ok(false)
        } else if rc == scal::SCAL_TIMED_OUT {
            Ok(false)
        } else {
            Err(format!("scal_completion_group_wait returned {rc}"))
        }
    }

    fn submit_and_wait(&mut self, api: &Api, ccb: Ccb, timeout: Duration) -> Result<()> {
        // Stop before the next PDMA chunk. Once submitted, do not abandon
        // the staging buffer while DMA can still be reading or writing it.
        check_not_stopped()?;
        let target = self.publish(api, ccb, 1)?;
        if !self.wait_draining(api, target, timeout)? {
            return Err(format!(
                "SCAL stream {} CG timeout after {timeout:?} waiting for target={target}",
                self.info.index
            )
            .into());
        }
        Ok(())
    }
}

struct CardCore {
    api: Arc<Api>,
    fd: c_int,
    scal: Handle,
    buffers: Vec<Handle>,
    _firmware: Box<[u32; 16]>,
}

impl CardCore {
    fn open_by_module(api: Arc<Api>, module_id: u8) -> Result<Self> {
        // SAFETY: explicit module_id assigned to us.
        let fd = unsafe { (api.hlthunk_open_by_module_id)(u32::from(module_id)) };
        // The application's restoration hook can itself change errno.
        let open_error = (fd < 0).then(crate::host::last_os_error);
        let restored = scal::restore_signals();
        if let Some(error) = open_error {
            return Err(
                format!("hlthunk_open_by_module_id({module_id}) failed ({fd}): {error}").into(),
            );
        }
        let mut core = Self {
            api,
            fd,
            scal: ptr::null_mut(),
            buffers: Vec::new(),
            _firmware: Box::new(scal::GAUDI2_COMPUTE_CONFIG),
        };
        restored?;
        let model = unsafe { (core.api.hlthunk_get_device_name_from_fd)(fd) };
        if model != scal::HLTHUNK_DEVICE_GAUDI2 {
            return Err(format!("module {module_id}: expected Gaudi 2, got {model}").into());
        }
        let mut handle = ptr::null_mut();
        let rc = unsafe {
            (core.api.scal_init)(
                fd,
                c":/default.json".as_ptr(),
                &mut handle,
                core._firmware.as_mut_ptr().cast(),
            )
        };
        let restored = scal::restore_signals();
        check("scal_init", rc)?;
        if handle.is_null() {
            return Err(format!("module {module_id}: null SCAL handle").into());
        }
        core.scal = handle;
        restored?;
        Ok(core)
    }

    fn find(
        &self,
        name: &CStr,
        lookup: unsafe extern "C" fn(Handle, *const std::ffi::c_char, *mut Handle) -> i32,
    ) -> Result<Handle> {
        let mut h = ptr::null_mut();
        check(&name.to_string_lossy(), unsafe {
            lookup(self.scal, name.as_ptr(), &mut h)
        })?;
        if h.is_null() {
            return Err(format!("null {name:?} handle").into());
        }
        Ok(h)
    }

    fn cluster(&self, name: &CStr, expected: u32) -> Result<ClusterInfo> {
        let h = self.find(name, self.api.scal_get_cluster_handle_by_name)?;
        let mut info = ClusterInfo::default();
        check("scal_cluster_get_info", unsafe {
            (self.api.scal_cluster_get_info)(h, &mut info)
        })?;
        if info.num_engines != expected || info.num_completions == 0 {
            return Err(format!(
                "cluster {name:?} mismatch: engines={} expected={expected} completions={}",
                info.num_engines, info.num_completions
            )
            .into());
        }
        Ok(info)
    }

    fn allocate(&mut self, name: &CStr, bytes: u64, align: u64) -> Result<CardAlloc> {
        let pool = self.find(name, self.api.scal_get_pool_handle_by_name)?;
        let mut p = PoolInfo::default();
        check("scal_pool_get_info", unsafe {
            (self.api.scal_pool_get_info)(pool, &mut p)
        })?;
        if p.free_size < bytes {
            return Err(format!(
                "pool {name:?} free {} < requested {bytes}",
                p.free_size
            )
            .into());
        }
        let mut h = ptr::null_mut();
        let mut info = BufferInfo::default();
        unsafe {
            check(
                "scal_allocate_aligned_buffer",
                (self.api.scal_allocate_aligned_buffer)(pool, bytes, align, &mut h),
            )?;
            if h.is_null() {
                return Err("null SCAL buffer".into());
            }
            self.buffers.push(h);
            check(
                "scal_buffer_get_info",
                (self.api.scal_buffer_get_info)(h, &mut info),
            )?;
        }
        if info.device_address == 0 {
            return Err(format!("pool {name:?} returned zero device_address").into());
        }
        if name == c"host_shared" && info.host_address.is_null() {
            return Err(format!("pool {name:?} returned null host_address").into());
        }
        Ok(CardAlloc {
            handle: h,
            info,
            bytes,
        })
    }
}

impl CardCore {
    /// Move everything that [Drop] releases into a new owner. The rest of
    /// this value then has nothing left to free.
    fn take_down(&mut self) -> Self {
        let (fd, scal, buffers) = detach(&mut self.fd, &mut self.scal, &mut self.buffers);
        Self {
            api: self.api.clone(),
            fd,
            scal,
            buffers,
            _firmware: std::mem::take(&mut self._firmware),
        }
    }
}

/// Leave a closed descriptor, no SCAL instance and no buffers behind.
fn detach(fd: &mut c_int, scal: &mut Handle, buffers: &mut Vec<Handle>) -> (c_int, Handle, Vec<Handle>) {
    (
        std::mem::replace(fd, -1),
        std::mem::replace(scal, ptr::null_mut()),
        std::mem::take(buffers),
    )
}

impl Drop for CardCore {
    fn drop(&mut self) {
        for &h in self.buffers.iter().rev() {
            // SAFETY: sole owner of SCAL buffers.
            let _ = unsafe { (self.api.scal_free_buffer)(h) };
        }
        self.buffers.clear();
        if !self.scal.is_null() {
            // SAFETY: sole owner of SCAL handle; all uverbs/DCCM maps already dropped.
            unsafe { (self.api.scal_destroy)(self.scal) };
            self.scal = ptr::null_mut();
            let _ = scal::restore_signals();
        }
        if self.fd >= 0 {
            // SAFETY: sole owner of core_fd; uverbs context already closed.
            let _ = unsafe { (self.api.hlthunk_close)(self.fd) };
            self.fd = -1;
            let _ = scal::restore_signals();
        }
    }
}

/// Owned Gaudi 2 card with SCAL + SM2 + HBM + SRAM + allowlisted NIC ARC DCCMs
/// (no `/dev/infiniband/uverbs*` context — used directly for no-links ARC/SCAL
/// selftests and embedded inside [`NicCard`]).
///
/// **Drop order is load-bearing:** `nic_dccms` unmap BEFORE `core` runs
/// `scal_destroy` and `hlthunk_close(core_fd)`.
pub struct LocalNicCard {
    pub module_id: u8,
    pub sysfs: CardSysfs,
    pub pre_snapshot: CardPortSnapshot,
    pub nic_dccms: BTreeMap<u8, NicDccmMap>,
    compute: CardStream,
    tx: CardStream,
    rx: CardStream,
    staging: CardAlloc,
    shared: CardAlloc,
    pub hbm_va: u64,
    pub hbm_bytes: u32,
    pub sram_va: u64,
    pub sram_bytes: u32,
    pub compute_edma: ClusterInfo,
    // Dropped BEFORE `core`: automatically retires any still-armed SM2 monitors
    // while local LBW targets and `scal` are still live.
    pub(super) sm2: Sm2Bank<LiveSm2>,
    core: CardCore,
}

/// Owned Gaudi 2 card with SCAL + SM2 + HBM + SRAM + allowlisted NIC ARC DCCMs +
/// zero-`libibverbs` [`UverbsContext`].
///
/// **Drop order is load-bearing:** `uverbs` closes FIRST (BEFORE `core_fd` in
/// `local`), then `local.nic_dccms` unmap BEFORE `local.core` runs `scal_destroy`
/// and `hlthunk_close(core_fd)`.
pub struct NicCard {
    pub uverbs: UverbsContext,
    pub local: LocalNicCard,
}

impl Deref for NicCard {
    type Target = LocalNicCard;
    fn deref(&self) -> &Self::Target {
        &self.local
    }
}

impl DerefMut for NicCard {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.local
    }
}

impl LocalNicCard {
    /// Never close. The card can still access memory of this session, so
    /// SCAL, the descriptor and all buffers stay until the process ends.
    pub(super) fn hold(&mut self) {
        std::mem::forget(self.core.take_down());
    }

    pub(super) fn clock_tick(&self) -> Result<u64> {
        Ok(self.core.api.time_sync(self.core.fd)?.device_time)
    }

    /// Open SCAL + SM2 + HBM + SRAM + PDMA/compute streams with ZERO NIC ARC DCCMs
    /// and ZERO `/dev/infiniband/uverbs*` contexts (used for PCIe P2P `dma-buf` transfers).
    pub fn open_compute_only(api: Arc<Api>, sysfs: CardSysfs, hbm_bytes: u32) -> Result<Self> {
        let pre_snapshot = if !sysfs.ib_name.is_empty() {
            CardPortSnapshot::read(&sysfs.ib_name)?
        } else {
            CardPortSnapshot {
                ib_name: String::new(),
                ports: BTreeMap::new(),
            }
        };
        check_not_stopped()?;
        let core = CardCore::open_by_module(api, sysfs.module_id)?;
        Self::from_core(core, sysfs, pre_snapshot, 0, hbm_bytes)
    }

    /// Open SCAL + SM2 + HBM + SRAM + allowlisted scale-up NIC ARC DCCMs WITHOUT
    /// opening `/dev/infiniband/uverbs*` AND without requiring the target port's
    /// wire link to be `ACTIVE/LinkUp` (for zero-wire-traffic single-card probes
    /// such as `nic-qprobe`, which must work on any single module even if its
    /// peer is unpopulated or links are down). Still captures `pre_snapshot` for
    /// 24-port sysfs non-interference verification.
    pub fn open_for_local_qprobe(
        api: Arc<Api>,
        sysfs: CardSysfs,
        requested_hw_mask: u32,
        hbm_bytes: u32,
    ) -> Result<Self> {
        let _ =
            super::uverbs::prepare_context_ib_mask(requested_hw_mask, sysfs.device_hw_ports_mask)?;
        let pre_snapshot = if !sysfs.ib_name.is_empty() {
            CardPortSnapshot::read(&sysfs.ib_name)?
        } else {
            CardPortSnapshot {
                ib_name: String::new(),
                ports: BTreeMap::new(),
            }
        };
        check_not_stopped()?;
        let core = CardCore::open_by_module(api, sysfs.module_id)?;
        Self::from_core(core, sysfs, pre_snapshot, requested_hw_mask, hbm_bytes)
    }

    /// Open SCAL + SM2 + HBM + SRAM + allowlisted scale-up NIC ARC DCCMs WITHOUT
    /// opening `/dev/infiniband/uverbs*` (for no-links ARC boot / bind-probe /
    /// PDMA / compute_edma selftests).
    pub fn open_without_links(
        api: Arc<Api>,
        sysfs: CardSysfs,
        requested_hw_mask: u32,
        hbm_bytes: u32,
    ) -> Result<Self> {
        let expected_ib_mask =
            super::uverbs::prepare_context_ib_mask(requested_hw_mask, sysfs.device_hw_ports_mask)?;
        let pre_snapshot = if !sysfs.ib_name.is_empty() {
            let snap = CardPortSnapshot::read(&sysfs.ib_name)?;
            snap.verify_active(expected_ib_mask)?;
            snap
        } else {
            CardPortSnapshot {
                ib_name: String::new(),
                ports: BTreeMap::new(),
            }
        };
        check_not_stopped()?;
        let core = CardCore::open_by_module(api, sysfs.module_id)?;
        Self::from_core(core, sysfs, pre_snapshot, requested_hw_mask, hbm_bytes)
    }

    /// Open SCAL + unified `g2cf_net_sos` (`768..=831`) / `g2cf_net_monitors`
    /// (`768..=815`) + HBM + SRAM + allowlisted scale-up NIC ARC DCCMs WITHOUT
    /// `/dev/infiniband/uverbs*` and WITHOUT requiring links up (for the single-card
    /// zero-wire `nic-prog-check` resident-program test under `compute-net.json`).
    pub fn open_for_local_prog(
        api: Arc<Api>,
        sysfs: CardSysfs,
        requested_hw_mask: u32,
        hbm_bytes: u32,
    ) -> Result<Self> {
        let _ =
            super::uverbs::prepare_context_ib_mask(requested_hw_mask, sysfs.device_hw_ports_mask)?;
        let pre_snapshot = if !sysfs.ib_name.is_empty() {
            CardPortSnapshot::read(&sysfs.ib_name)?
        } else {
            CardPortSnapshot {
                ib_name: String::new(),
                ports: BTreeMap::new(),
            }
        };
        check_not_stopped()?;
        let core = CardCore::open_by_module(api, sysfs.module_id)?;
        Self::from_core_with_layout(
            core,
            sysfs,
            pre_snapshot,
            requested_hw_mask,
            hbm_bytes,
            Sm2PoolLayout::UnifiedNet,
        )
    }

    fn from_core(
        core: CardCore,
        sysfs: CardSysfs,
        pre_snapshot: CardPortSnapshot,
        requested_hw_mask: u32,
        hbm_bytes: u32,
    ) -> Result<Self> {
        Self::from_core_with_layout(
            core,
            sysfs,
            pre_snapshot,
            requested_hw_mask,
            hbm_bytes,
            Sm2PoolLayout::LegacyWtd,
        )
    }

    fn from_core_with_layout(
        mut core: CardCore,
        sysfs: CardSysfs,
        pre_snapshot: CardPortSnapshot,
        requested_hw_mask: u32,
        hbm_bytes: u32,
        sm2_layout: Sm2PoolLayout,
    ) -> Result<Self> {
        let sram_total = u64::from(unsafe { (core.api.scal_get_sram_size)(core.scal) });
        let expected_sram = match sm2_layout {
            Sm2PoolLayout::LegacyWtd => SRAM_BYTES - SCAL_BARRIER_BYTES,
            Sm2PoolLayout::UnifiedNet => SRAM_BYTES,
        };
        if sram_total != expected_sram {
            return Err(format!(
                "module {}: unexpected SCAL usable SRAM {sram_total} (expected {expected_sram})",
                sysfs.module_id
            )
            .into());
        }
        let sram_span = Arena::sram(sram_total)?.backing();
        let sram_va = sram_span.address();
        let sram_bytes =
            u32::try_from(sram_span.bytes().min(SRAM_BYTES - SCAL_BARRIER_BYTES))?;
        if !safe_sram_pool(sram_va as u32, sram_bytes) {
            return Err(format!(
                "module {}: SRAM span {sram_va:#x}+{sram_bytes:#x} failed safe_sram_pool",
                sysfs.module_id
            )
            .into());
        }

        let compute_edma = core.cluster(c"compute_edma", 5)?;
        let compute = CardStream::bind(
            &mut core,
            c"compute1",
            c"compute_completion_queue1",
            COMPUTE_INDEX,
        )?;
        let tx = CardStream::bind(&mut core, c"pdma_tx0", c"pdma_tx_completion_queue0", 6)?;
        let rx = CardStream::bind(&mut core, c"pdma_rx0", c"pdma_rx_completion_queue0", 3)?;
        let staging = core.allocate(c"host_shared", STAGING_BYTES, 4096)?;
        let shared_bytes = match sm2_layout {
            Sm2PoolLayout::LegacyWtd => SHARED_BYTES,
            Sm2PoolLayout::UnifiedNet => SHARED_BYTES_UNIFIED_NET,
        };
        let shared = core.allocate(c"hbm_shared", shared_bytes, 4096)?;
        let hbm_alloc = core.allocate(c"global_hbm", u64::from(hbm_bytes), 4096)?;
        let hbm_va = hbm_alloc.info.device_address;
        // Enforce first-128-MiB HBM exclusion unconditionally.
        if !safe_hbm_pool(hbm_va as u32, (hbm_va >> 32) as u32, hbm_bytes) {
            return Err(format!(
                "module {}: global_hbm {hbm_va:#x}+{hbm_bytes:#x} violates first-128 MiB HBM guard",
                sysfs.module_id
            )
            .into());
        }

        let (nic_dccms, sm2) = map_network(
            &core.api, core.scal, core.fd, &sysfs, requested_hw_mask, sm2_layout,
            |name, lookup| core.find(name, lookup),
        )?;

        Ok(Self {
            module_id: sysfs.module_id,
            sysfs,
            pre_snapshot,
            nic_dccms,
            compute,
            tx,
            rx,
            staging,
            shared,
            hbm_va,
            hbm_bytes,
            sram_va,
            sram_bytes,
            compute_edma,
            sm2,
            core,
        })
    }
}

pub(super) type Dccms = BTreeMap<u8, NicDccmMap>;
pub(super) type NetworkSync = Sm2Bank<LiveSm2>;
type Lookup = unsafe extern "C" fn(Handle, *const std::ffi::c_char, *mut Handle) -> i32;

// Both owners keep these mappings strictly inside the SCAL descriptor lifetime.
pub(super) fn map_network(
    api: &Arc<Api>, scal: Handle, fd: c_int, sysfs: &CardSysfs,
    requested_hw_mask: u32, sm2_layout: Sm2PoolLayout,
    find: impl Fn(&CStr, Lookup) -> Result<Handle>,
) -> Result<(Dccms, NetworkSync)> {
    // Discover private SM2 SOB + monitor pools for the selected layout.
    let (sob_name, mon_name) = match sm2_layout {
        Sm2PoolLayout::LegacyWtd => (c"g2cf_sos", c"g2cf_monitors"),
        Sm2PoolLayout::UnifiedNet => (c"g2cf_net_sos", c"g2cf_net_monitors"),
    };
    let sob_h = find(sob_name, api.scal_get_so_pool_handle_by_name)?;
    let mon_h = find(mon_name, api.scal_get_so_monitor_handle_by_name)?;
    let mut s_info = SoPoolInfo::default();
    let mut m_info = SoPoolInfo::default();
    let mut sm_info = SmInfo::default();
    unsafe {
        check("SM2 SOB pool info", (api.scal_so_pool_get_info)(sob_h, &mut s_info))?;
        check(
            "SM2 monitor pool info",
            (api.scal_monitor_pool_get_info)(mon_h, &mut m_info),
        )?;
        check(
            "SM2 info",
            (api.scal_get_sm_info)(scal, SM2_INDEX, &mut sm_info),
        )?;
    }
    if sm_info.idx != SM2_INDEX
        || sm_info.objs.is_null()
        || !sm_info.objs.is_aligned()
        || s_info.scal != scal
        || m_info.scal != scal
        || s_info.sm_index != SM2_INDEX
        || m_info.sm_index != SM2_INDEX
        || s_info.sm_base_addr != SM2_BASE
        || !matches!(m_info.sm_base_addr, 0 | SM2_BASE)
        || s_info.base_idx != sm2_layout.sob_base()
        || s_info.size != sm2_layout.sob_count()
        || m_info.base_idx != sm2_layout.mon_base()
        || m_info.size != sm2_layout.mon_count()
    {
        return Err(format!(
            "module {}: unexpected SM2 pool layout sob={}+{} mon={}+{} (expected {}+{}, {}+{})",
            sysfs.module_id,
            s_info.base_idx,
            s_info.size,
            m_info.base_idx,
            m_info.size,
            sm2_layout.sob_base(),
            sm2_layout.sob_count(),
            sm2_layout.mon_base(),
            sm2_layout.mon_count(),
        )
        .into());
    }

    // SAFETY: `sm_info.objs` was validated above and `sm2` drops strictly before `core`.
    let sm2_backend = unsafe { LiveSm2::new(api.clone(), sm_info.objs)? };
    let sm2 = Sm2Bank::new_with_layout(
        sm2_backend,
        sysfs.module_id,
        requested_hw_mask,
        sm2_layout,
    )?;
    // Read-only audit: prove every monitor in this pool starts strictly idle (`0x0` or `0x200`).
    let _ = sm2.audit_pool_monitors_idle()?;

    // Map ONLY the scale-up NIC ARC DCCMs belonging to `requested_hw_mask`.
    let mut nic_dccms = BTreeMap::new();
    for hw_port in 0..n::MAX_PORTS as u8 {
        if requested_hw_mask & (1u32 << hw_port) != 0 {
            let map = NicDccmMap::open(api, fd, hw_port)?;
            nic_dccms.insert(hw_port, map);
        }
    }

    Ok((nic_dccms, sm2))
}

impl NicCard {
    pub fn open(
        api: Arc<Api>,
        sysfs: CardSysfs,
        requested_hw_mask: u32,
        hbm_bytes: u32,
    ) -> Result<Self> {
        Self::open_with_layout(
            api,
            sysfs,
            requested_hw_mask,
            hbm_bytes,
            Sm2PoolLayout::LegacyWtd,
        )
    }

    /// Open a multi-card [`NicCard`] using the unified frozen `g2cf_net_sos` (`768..=831`)
    /// and `g2cf_net_monitors` (`768..=815`) pools (`compute-net.json`), with live
    /// `/dev/infiniband/uverbs*` scale-up ports and `2 MiB` `hbm_shared`.
    pub fn open_for_prog_exchange(
        api: Arc<Api>,
        sysfs: CardSysfs,
        requested_hw_mask: u32,
        hbm_bytes: u32,
    ) -> Result<Self> {
        Self::open_with_layout(
            api,
            sysfs,
            requested_hw_mask,
            hbm_bytes,
            Sm2PoolLayout::UnifiedNet,
        )
    }

    pub fn open_with_layout(
        api: Arc<Api>,
        sysfs: CardSysfs,
        requested_hw_mask: u32,
        hbm_bytes: u32,
        sm2_layout: Sm2PoolLayout,
    ) -> Result<Self> {
        let pre_snapshot = Self::check_links(&sysfs, requested_hw_mask)?;
        let core = CardCore::open_by_module(api, sysfs.module_id)?;
        let uverbs = Self::attach_links(&sysfs, requested_hw_mask, core.fd)?;
        let local = LocalNicCard::from_core_with_layout(
            core,
            sysfs,
            pre_snapshot,
            requested_hw_mask,
            hbm_bytes,
            sm2_layout,
        )?;
        Ok(Self { uverbs, local })
    }

    pub(super) fn check_links(sysfs: &CardSysfs, requested_hw_mask: u32) -> Result<CardPortSnapshot> {
        let expected_ib_mask =
            super::uverbs::prepare_context_ib_mask(requested_hw_mask, sysfs.device_hw_ports_mask)?;
        if sysfs.ib_name.is_empty()
            || sysfs.uverbs_path.as_os_str().is_empty()
            || !sysfs.uverbs_path.exists()
        {
            return Err(format!(
                "module {} (accel{}, ib={}): link device {} is not present (links disabled in box); refusing cleanly",
                sysfs.module_id,
                sysfs.accel_index,
                if sysfs.ib_name.is_empty() {
                    "<none>"
                } else {
                    &sysfs.ib_name
                },
                if sysfs.uverbs_path.as_os_str().is_empty() {
                    "/dev/infiniband/uverbs*".to_owned()
                } else {
                    sysfs.uverbs_path.display().to_string()
                }
            )
            .into());
        }
        let pre_snapshot = CardPortSnapshot::read(&sysfs.ib_name)?;
        // Live pre-traffic link proof BEFORE opening any device node.
        pre_snapshot.verify_active(expected_ib_mask)?;
        check_not_stopped()?;

        Ok(pre_snapshot)
    }

    pub(super) fn attach_links(sysfs: &CardSysfs, requested_hw_mask: u32, fd: c_int) -> Result<UverbsContext> {
        let expected_ib_mask =
            super::uverbs::prepare_context_ib_mask(requested_hw_mask, sysfs.device_hw_ports_mask)?;
        let uverbs = UverbsContext::open(
            &sysfs.uverbs_path,
            fd,
            requested_hw_mask,
            sysfs.device_hw_ports_mask,
        )?;
        println!(
            "  GET_CONTEXT mod {} ({}): req_hw={:#010x} exp_ib={:#010x} -> resp.ports_mask={:#010x} resp.hw_ports_mask={:#010x} resp.ext_ports_mask={:#010x} cap_mask={:#x}",
            sysfs.module_id,
            sysfs.ib_name,
            requested_hw_mask,
            expected_ib_mask,
            uverbs.allowed_ib_mask,
            uverbs.device_hw_mask,
            uverbs.device_ext_ib_mask,
            uverbs.cap_mask,
        );
        if uverbs.device_hw_mask != 0x00ff_ffff || uverbs.device_ext_ib_mask != 0x0180_0200 {
            eprintln!(
                "  WARN mod {} ({}): resp.hw_ports_mask={:#010x} resp.ext_ports_mask={:#010x} (differs from nominal 0x00ff_ffff / 0x0180_0200)",
                sysfs.module_id,
                sysfs.ib_name,
                uverbs.device_hw_mask,
                uverbs.device_ext_ib_mask,
            );
        }

        let mut audit_errs = Vec::new();
        // Confirm IB port numbering (`ib = hw + 1` when all 24 HW ports enabled) from the
        // card's own `ext_ports_mask` (`IB 9, 23, 24 == HW 8, 22, 23`).
        match verify_external_port_numbering(uverbs.device_hw_mask, uverbs.device_ext_ib_mask) {
            Ok(()) => println!(
                "  EXT_NUMBERING_OK mod {} ({}): hw_ports_mask={:#010x} maps HLS2 ext HW 8,22,23 -> ext_ports_mask={:#010x} (IB=HW+1 confirmed)",
                sysfs.module_id,
                sysfs.ib_name,
                uverbs.device_hw_mask,
                uverbs.device_ext_ib_mask,
            ),
            Err(e) => audit_errs.push(format!("module {}: {e}", sysfs.module_id)),
        }

        // Verify live kernel port state (ACTIVE + LinkUp) AND HBL QUERY_PORT limits across
        // ALL owned ports of this card before returning any mismatch.
        for hw_port in 0..n::MAX_PORTS as u8 {
            if requested_hw_mask & (1u32 << hw_port) == 0 {
                continue;
            }
            let ib_port = match uverbs.ib_port_for_hw(hw_port) {
                Ok(p) => p,
                Err(e) => {
                    audit_errs.push(format!("module {} HW {hw_port}: {e}", sysfs.module_id));
                    continue;
                }
            };
            match uverbs.query_ib_port(ib_port) {
                Ok(ib_q) => {
                    if ib_q.state != 4 || ib_q.phys_state != 5 {
                        audit_errs.push(format!(
                            "module {} IB port {ib_port} (HW {hw_port}) not ACTIVE/LinkUp via QUERY_PORT: state={} phys_state={}",
                            sysfs.module_id, ib_q.state, ib_q.phys_state
                        ));
                    }
                    match uverbs.query_hbl_port(ib_port) {
                        Ok(qp_info) => {
                            if let Err(e) = validate_hbl_query_port_gaudi2(hw_port, &qp_info) {
                                audit_errs.push(format!(
                                    "module {} IB port {ib_port} (HW {hw_port}): {e}",
                                    sysfs.module_id
                                ));
                            }
                            println!(
                                "  QUERY_PORT mod {} ({}): ib_port={ib_port} hw_port={hw_port} state={} phys_state={} active_mtu={} max_qps={} max_cqs={} max_fifos={} (g2_macro={} g2_phys={})",
                                sysfs.module_id,
                                sysfs.ib_name,
                                ib_q.state,
                                ib_q.phys_state,
                                ib_q.active_mtu,
                                qp_info.max_num_of_qps,
                                qp_info.max_num_of_cqs,
                                qp_info.max_num_of_usr_fifos,
                                qp_info.nic_macro_idx,
                                qp_info.nic_phys_port_idx,
                            );
                        }
                        Err(e) => audit_errs.push(format!(
                            "module {} IB port {ib_port} (HW {hw_port}) HBL QUERY_PORT failed: {e}",
                            sysfs.module_id
                        )),
                    }
                }
                Err(e) => audit_errs.push(format!(
                    "module {} IB port {ib_port} (HW {hw_port}) IB QUERY_PORT failed: {e}",
                    sysfs.module_id
                )),
            }
        }
        if !audit_errs.is_empty() {
            // `uverbs` drops cleanly before `core` here.
            return Err(audit_errs.join("; ").into());
        }

        Ok(uverbs)
    }

    pub fn compute_edma_fence3_addrs() -> [u64; 5] {
        LocalNicCard::compute_edma_fence3_addrs()
    }
}

impl LocalNicCard {
    /// Borrow the underlying `/dev/accel/accel*` file descriptor (e.g. for `dmabuf` ioctls).
    pub fn core_fd(&self) -> std::os::fd::BorrowedFd<'_> {
        // SAFETY: `self.core.fd` is an open accel fd owned for the lifetime of `self`.
        unsafe { std::os::fd::BorrowedFd::borrow_raw(self.core.fd) }
    }

    pub fn sob_lbw(&self, idx: u32) -> Result<u32> {
        self.sm2.sob_lbw(idx)
    }

    pub fn sob_lbw64(&self, idx: u32) -> Result<u64> {
        self.sm2.sob_lbw64(idx)
    }

    pub fn read_sob(&self, idx: u32) -> Result<u32> {
        self.sm2.read_sob(idx)
    }

    pub fn read_all_sobs(&self) -> [u32; G2CF_SOB_COUNT as usize] {
        self.sm2.read_all_sobs()
    }

    pub fn write_sob(&mut self, idx: u32, raw_val: u32) -> Result<()> {
        self.sm2.write_sob(idx, raw_val)
    }

    pub fn clear_sob(&mut self, idx: u32) -> Result<()> {
        self.sm2.clear_sob(idx)
    }

    pub fn clear_all_sobs(&mut self) -> Result<()> {
        self.sm2.clear_all_sobs()
    }

    pub fn read_mon_status(&self, mon_idx: u32) -> Result<u32> {
        self.sm2.read_mon_status(mon_idx)
    }

    pub fn audit_monitors_idle(&self) -> Result<[u32; G2CF_MON_COUNT as usize]> {
        self.sm2.audit_monitors_idle()
    }

    pub fn audit_pool_monitors_idle(&self) -> Result<Vec<u32>> {
        self.sm2.audit_pool_monitors_idle()
    }

    pub fn shared_device_va(&self) -> u64 {
        self.shared.info.device_address
    }

    pub fn shared_core_addr(&self) -> u32 {
        self.shared.info.core_address
    }

    pub fn shared_bytes(&self) -> u64 {
        self.shared.bytes
    }

    pub fn armed_monitor_count(&self) -> usize {
        self.sm2.armed_count()
    }

    /// Bounded poll until `read_sob(idx) >= target`. Returns `Ok(val)` or timeout error.
    pub fn wait_sob(&self, idx: u32, target: u32, timeout: Duration) -> Result<u32> {
        let start = Instant::now();
        loop {
            check_not_stopped()?;
            let v = self.read_sob(idx)? & 0x7fff;
            if v >= target {
                return Ok(v);
            }
            if start.elapsed() >= timeout {
                return Err(format!(
                    "module {} SOB {idx} timeout after {timeout:?}: got {v}, expected >= {target}",
                    self.module_id
                )
                .into());
            }
            std::hint::spin_loop();
        }
    }

    /// Delegate strictly through the single audited SM2 monitor gateway in `sm2.rs`.
    pub fn arm_monitor(&mut self, cfg: MonitorArmConfig) -> Result<()> {
        self.sm2.arm_monitor(cfg)
    }

    /// Configure a private SM2 monitor payload/config without arming it,
    /// for on-card QMAN self-arming probes (`Q1`).
    pub fn configure_monitor_unarmed(&mut self, cfg: MonitorArmConfig) -> Result<u32> {
        self.sm2.configure_monitor_unarmed(cfg)
    }

    /// Silently disarm ONLY NIC-targeting monitors, keeping compute waiter monitors live
    /// during uncoordinated teardown.
    pub fn retire_nic_monitors_only(&mut self) -> Result<usize> {
        self.sm2.retire_nic_monitors_only()
    }

    /// Retire any still-armed monitors cleanly before closing SCAL/fd (zero writes when
    /// no monitors were armed).
    pub fn retire_armed_monitors(&mut self) -> Result<usize> {
        self.sm2.retire_armed_monitors()
    }

    pub fn retire_armed_monitors_detailed(&mut self) -> Result<Vec<RetiredMonitorReport>> {
        self.sm2.retire_armed_monitors_detailed()
    }

    fn check_owned_span(&self, addr: u64, bytes: usize) -> Result<()> {
        if bytes == 0 {
            return Err("zero-byte transfer".into());
        }
        let b = u64::try_from(bytes)?;
        let in_hbm = addr >= self.hbm_va
            && addr.checked_add(b).is_some_and(|e| e <= self.hbm_va + u64::from(self.hbm_bytes));
        let in_sram = addr >= self.sram_va
            && addr.checked_add(b).is_some_and(|e| e <= self.sram_va + u64::from(self.sram_bytes));
        let in_shared = addr >= self.shared.info.device_address
            && addr
                .checked_add(b)
                .is_some_and(|e| e <= self.shared.info.device_address + self.shared.bytes);
        if !(in_hbm || in_sram || in_shared) {
            return Err(format!(
                "module {} address {addr:#x}+{bytes:#x} outside owned HBM/SRAM/shared",
                self.module_id
            )
            .into());
        }
        Ok(())
    }

    pub fn upload(&mut self, dst_va: u64, data: &[u8]) -> Result<()> {
        self.check_owned_span(dst_va, data.len())?;
        let chunk_max = STAGING_BYTES as usize;
        for (idx, chunk) in data.chunks(chunk_max).enumerate() {
            let target = dst_va + (idx * chunk_max) as u64;
            unsafe {
                ptr::copy_nonoverlapping(
                    chunk.as_ptr(),
                    self.staging.info.host_address.cast::<u8>(),
                    chunk.len(),
                );
            }
            let mut ccb = self.tx.builder()?;
            ccb.pdma(
                Direction::HostToDevice,
                self.tx.completion(),
                &[Transfer {
                    src: self.staging.info.device_address,
                    dst: target,
                    bytes: chunk.len() as u32,
                }],
            )?;
            self.tx
                .submit_and_wait(&self.core.api, ccb, Duration::from_secs(2))?;
        }
        Ok(())
    }

    pub fn download(&mut self, src_va: u64, bytes: usize) -> Result<Vec<u8>> {
        self.check_owned_span(src_va, bytes)?;
        let mut out = vec![0u8; bytes];
        let chunk_max = STAGING_BYTES as usize;
        for (idx, part) in out.chunks_mut(chunk_max).enumerate() {
            let source = src_va + (idx * chunk_max) as u64;
            let host = self.staging.info.host_address.cast::<u8>();
            // Poison staging before D2H so a silent missing DMA can never pass.
            unsafe { ptr::write_bytes(host, 0xd3, part.len()) };
            let mut ccb = self.rx.builder()?;
            ccb.pdma(
                Direction::DeviceToHost,
                self.rx.completion(),
                &[Transfer {
                    src: source,
                    dst: self.staging.info.device_address,
                    bytes: part.len() as u32,
                }],
            )?;
            self.rx
                .submit_and_wait(&self.core.api, ccb, Duration::from_secs(2))?;
            unsafe {
                ptr::copy_nonoverlapping(host, part.as_mut_ptr(), part.len());
            }
        }
        Ok(out)
    }

    fn upload_p2p_chunks(
        &mut self,
        dst_va: u64,
        data: &[u8],
        op_label: &str,
    ) -> std::result::Result<(), PdmaP2pError> {
        if data.is_empty() {
            return Err(PdmaP2pError::PreSubmit(format!(
                "mod {} {op_label}: zero-byte transfer",
                self.module_id
            )));
        }
        let chunk_max = STAGING_BYTES as usize;
        let total_chunks = data.len().div_ceil(chunk_max);
        run_p2p_chunk_loop(total_chunks, |idx| {
            let start_off = idx * chunk_max;
            let chunk = &data[start_off..(start_off + chunk_max).min(data.len())];
            let target_va = dst_va
                .checked_add(start_off as u64)
                .ok_or_else(|| PdmaP2pError::PreSubmit("upload VA overflow".into()))?;
            let chunk_bytes = u32::try_from(chunk.len())
                .map_err(|e| PdmaP2pError::PreSubmit(e.to_string()))?;
            let mut ccb = self
                .tx
                .builder()
                .map_err(|e| PdmaP2pError::PreSubmit(e.to_string()))?;
            ccb.pdma(
                Direction::HostToDevice,
                self.tx.completion(),
                &[Transfer {
                    src: self.staging.info.device_address,
                    dst: target_va,
                    bytes: chunk_bytes,
                }],
            )
            .map_err(|e| PdmaP2pError::PreSubmit(e.to_string()))?;
            unsafe {
                ptr::copy_nonoverlapping(
                    chunk.as_ptr(),
                    self.staging.info.host_address.cast::<u8>(),
                    chunk.len(),
                );
            }
            let ctx_label = format!(
                "mod {} pdma_tx0 {op_label} chunk {}/{} (dst={target_va:#018x}, bytes={chunk_bytes})",
                self.module_id,
                idx + 1,
                total_chunks
            );
            let api = &self.core.api;
            run_p2p_submit_and_drain(
                &mut self.tx,
                P2pStreamKind::ReadTx,
                &ctx_label,
                Duration::from_secs(2),
                |tx| tx.publish_p2p(api, ccb, 1, P2pStreamKind::ReadTx),
                |tx, target| tx.poll_completion_once(api, target),
            )?;
            Ok(())
        })
    }

    fn download_p2p_chunks(
        &mut self,
        src_va: u64,
        bytes: usize,
        op_label: &str,
    ) -> std::result::Result<Vec<u8>, PdmaP2pError> {
        if bytes == 0 {
            return Err(PdmaP2pError::PreSubmit(format!(
                "mod {} {op_label}: zero-byte transfer",
                self.module_id
            )));
        }
        let mut out = vec![0u8; bytes];
        let chunk_max = STAGING_BYTES as usize;
        let total_chunks = bytes.div_ceil(chunk_max);
        run_p2p_chunk_loop(total_chunks, |idx| {
            let start_off = idx * chunk_max;
            let end_off = (start_off + chunk_max).min(bytes);
            let part = &mut out[start_off..end_off];
            let source_va = src_va
                .checked_add(start_off as u64)
                .ok_or_else(|| PdmaP2pError::PreSubmit("download VA overflow".into()))?;
            let chunk_bytes = u32::try_from(part.len())
                .map_err(|e| PdmaP2pError::PreSubmit(e.to_string()))?;
            let mut ccb = self
                .rx
                .builder()
                .map_err(|e| PdmaP2pError::PreSubmit(e.to_string()))?;
            ccb.pdma(
                Direction::DeviceToHost,
                self.rx.completion(),
                &[Transfer {
                    src: source_va,
                    dst: self.staging.info.device_address,
                    bytes: chunk_bytes,
                }],
            )
            .map_err(|e| PdmaP2pError::PreSubmit(e.to_string()))?;
            let host = self.staging.info.host_address.cast::<u8>();
            // Poison staging before D2H so a silent missing DMA can never pass.
            unsafe { ptr::write_bytes(host, 0xd3, part.len()) };
            let ctx_label = format!(
                "mod {} pdma_rx0 {op_label} chunk {}/{} (src={source_va:#018x}, bytes={chunk_bytes})",
                self.module_id,
                idx + 1,
                total_chunks
            );
            let api = &self.core.api;
            run_p2p_submit_and_drain(
                &mut self.rx,
                P2pStreamKind::WriteRx,
                &ctx_label,
                Duration::from_secs(2),
                |rx| rx.publish_p2p(api, ccb, 1, P2pStreamKind::WriteRx),
                |rx, target| rx.poll_completion_once(api, target),
            )?;
            unsafe {
                ptr::copy_nonoverlapping(host, part.as_mut_ptr(), part.len());
            }
            Ok(())
        })?;
        Ok(out)
    }

    /// Upload bytes via PDMA H2D (`pdma_tx0`) to an explicitly validated raw HBM VA
    /// (exporter `dmabuf` buffer), enforcing the first-128 MiB HBM guard and strict
    /// `PreSubmit` vs `PostSubmit` error separation. Stops at the first failed chunk.
    pub fn upload_to_raw_hbm(
        &mut self,
        dst_va: u64,
        data: &[u8],
    ) -> std::result::Result<(), PdmaP2pError> {
        let bytes =
            u32::try_from(data.len()).map_err(|e| PdmaP2pError::PreSubmit(e.to_string()))?;
        if !safe_hbm_pool(dst_va as u32, (dst_va >> 32) as u32, bytes) {
            return Err(PdmaP2pError::PreSubmit(format!(
                "module {} raw HBM upload {dst_va:#018x}+{bytes:#x} violates first-128 MiB/HBM guard",
                self.module_id
            )));
        }
        self.upload_p2p_chunks(dst_va, data, "upload_exp_raw")
    }

    /// Download bytes via PDMA D2H (`pdma_rx0`) from an explicitly validated raw HBM VA
    /// (exporter `dmabuf` buffer), enforcing the first-128 MiB HBM guard and strict
    /// `PreSubmit` vs `PostSubmit` error separation. Stops at the first failed chunk.
    pub fn download_from_raw_hbm(
        &mut self,
        src_va: u64,
        bytes: usize,
    ) -> std::result::Result<Vec<u8>, PdmaP2pError> {
        let len_u32 = u32::try_from(bytes).map_err(|e| PdmaP2pError::PreSubmit(e.to_string()))?;
        if !safe_hbm_pool(src_va as u32, (src_va >> 32) as u32, len_u32) {
            return Err(PdmaP2pError::PreSubmit(format!(
                "module {} raw HBM download {src_va:#018x}+{len_u32:#x} violates first-128 MiB/HBM guard",
                self.module_id
            )));
        }
        self.download_p2p_chunks(src_va, bytes, "download_exp_raw")
    }

    /// Upload bytes via PDMA H2D (`pdma_tx0`) to an owned local HBM/SRAM buffer during
    /// PCIe P2P sessions, with strict `PreSubmit` vs `PostSubmit` error separation.
    /// Stops at the first failed chunk.
    pub fn upload_p2p_owned(
        &mut self,
        dst_va: u64,
        data: &[u8],
    ) -> std::result::Result<(), PdmaP2pError> {
        self.check_owned_span(dst_va, data.len())
            .map_err(|e| PdmaP2pError::PreSubmit(e.to_string()))?;
        self.upload_p2p_chunks(dst_va, data, "upload_imp")
    }

    /// Download bytes via PDMA D2H (`pdma_rx0`) from an owned local HBM/SRAM buffer
    /// during PCIe P2P sessions, with strict `PreSubmit` vs `PostSubmit` error separation.
    /// Stops at the first failed chunk.
    pub fn download_p2p_owned(
        &mut self,
        src_va: u64,
        bytes: usize,
    ) -> std::result::Result<Vec<u8>, PdmaP2pError> {
        self.check_owned_span(src_va, bytes)
            .map_err(|e| PdmaP2pError::PreSubmit(e.to_string()))?;
        self.download_p2p_chunks(src_va, bytes, "download_imp")
    }

    /// Read-only completion counter poll for a previously submitted P2P transfer
    /// (issues ZERO commands, ignores `SIGTERM`/`SIGINT`). Used during the post-submit
    /// hold loop to detect late retirement.
    pub fn poll_p2p_completion(
        &mut self,
        stream: P2pStreamKind,
        target: u64,
    ) -> std::result::Result<bool, String> {
        match stream {
            P2pStreamKind::ReadTx => self.tx.poll_completion_once(&self.core.api, target),
            P2pStreamKind::WriteRx => self.rx.poll_completion_once(&self.core.api, target),
        }
    }

    /// Execute one synchronous PCIe P2P DMA READ (`peer_dmabuf_va` in Host PMMU space ->
    /// local owned HBM or 48 MiB SRAM) on `pdma_tx0` (`Direction::HostToDevice`).
    ///
    /// Strictly returns `PreSubmit` ONLY before `scal_stream_submit` begins; EVERY
    /// failure at or after `scal_stream_submit` (submit error, 2 s timeout, wait error,
    /// `cg_get_info` error) returns `PostSubmit` so the caller enters the pinned hold.
    pub fn pdma_p2p_read(
        &mut self,
        peer_dmabuf_va: u64,
        local_dst_va: u64,
        bytes: u32,
    ) -> std::result::Result<Duration, PdmaP2pError> {
        self.check_owned_span(local_dst_va, bytes as usize)
            .map_err(|e| PdmaP2pError::PreSubmit(e.to_string()))?;
        let mut ccb = self
            .tx
            .builder()
            .map_err(|e| PdmaP2pError::PreSubmit(e.to_string()))?;
        ccb.pdma(
            Direction::HostToDevice,
            self.tx.completion(),
            &[Transfer {
                src: peer_dmabuf_va,
                dst: local_dst_va,
                bytes,
            }],
        )
        .map_err(|e| PdmaP2pError::PreSubmit(e.to_string()))?;
        let ctx_label = format!(
            "mod {} pdma_tx0 P2P READ (peer={peer_dmabuf_va:#018x} -> local={local_dst_va:#018x}, bytes={bytes})",
            self.module_id
        );
        let api = &self.core.api;
        run_p2p_submit_and_drain(
            &mut self.tx,
            P2pStreamKind::ReadTx,
            &ctx_label,
            Duration::from_secs(2),
            |tx| tx.publish_p2p(api, ccb, 1, P2pStreamKind::ReadTx),
            |tx, target| tx.poll_completion_once(api, target),
        )
    }

    /// Execute one synchronous PCIe P2P DMA WRITE (local owned HBM or 48 MiB SRAM ->
    /// `peer_dmabuf_va` in Host PMMU space) on `pdma_rx0` (`Direction::DeviceToHost`).
    ///
    /// Strictly returns `PreSubmit` ONLY before `scal_stream_submit` begins; EVERY
    /// failure at or after `scal_stream_submit` (submit error, 2 s timeout, wait error,
    /// `cg_get_info` error) returns `PostSubmit` so the caller enters the pinned hold.
    pub fn pdma_p2p_write(
        &mut self,
        local_src_va: u64,
        peer_dmabuf_va: u64,
        bytes: u32,
    ) -> std::result::Result<Duration, PdmaP2pError> {
        self.check_owned_span(local_src_va, bytes as usize)
            .map_err(|e| PdmaP2pError::PreSubmit(e.to_string()))?;
        let mut ccb = self
            .rx
            .builder()
            .map_err(|e| PdmaP2pError::PreSubmit(e.to_string()))?;
        ccb.pdma(
            Direction::DeviceToHost,
            self.rx.completion(),
            &[Transfer {
                src: local_src_va,
                dst: peer_dmabuf_va,
                bytes,
            }],
        )
        .map_err(|e| PdmaP2pError::PreSubmit(e.to_string()))?;
        let ctx_label = format!(
            "mod {} pdma_rx0 P2P WRITE (local={local_src_va:#018x} -> peer={peer_dmabuf_va:#018x}, bytes={bytes})",
            self.module_id
        );
        let api = &self.core.api;
        run_p2p_submit_and_drain(
            &mut self.rx,
            P2pStreamKind::WriteRx,
            &ctx_label,
            Duration::from_secs(2),
            |rx| rx.publish_p2p(api, ccb, 1, P2pStreamKind::WriteRx),
            |rx, target| rx.poll_completion_once(api, target),
        )
    }

    /// Submit a 5-rank stock `compute_edma` static QMAN job onto `compute1` without waiting yet.
    ///
    /// - If `wait_fence3` is true, all 5 engines begin with `PACKET_FENCE(CP_FENCE3)`.
    /// - Engine 0 performs `LIN_DMA(copy_src -> copy_dst, copy_bytes)` if `copy_bytes > 0`.
    /// - All 5 engines finish with `MSG_LONG(+1, EB|MB)` to `signal_sob_idx` (so SOB reaches +5).
    ///
    /// Returns the expected `compute1` CG target counter.
    pub fn submit_compute_edma_step(
        &mut self,
        page_index: u64,
        wait_fence3: bool,
        copy: Option<(u64, u64, u32)>,
        signal_sob_idx: u32,
    ) -> Result<u64> {
        let signal_addr = self.sob_lbw64(signal_sob_idx)?;
        if let Some((src, dst, len)) = copy {
            self.check_owned_span(src, len as usize)?;
            self.check_owned_span(dst, len as usize)?;
        }
        let msg_long = [
            g2cf_proto::network::sm2::SOB_ADD_ONE,
            (3 << 24) | (1 << 29) | (1 << 31),
            signal_addr as u32,
            (signal_addr >> 32) as u32,
        ];
        // Build identical-length programs for all 5 compute_edma engines.
        let mut eng0 = Vec::new();
        let mut other = Vec::new();
        if wait_fence3 {
            eng0.extend_from_slice(&qman_fence3());
            other.extend_from_slice(&qman_fence3());
        }
        if let Some((src, dst, len)) = copy {
            // Tier B gaudi2_packets.h PACKET_LIN_DMA (opcode=9, MB=1, EB=0).
            eng0.extend_from_slice(&[
                len,
                0x8900_0000,
                src as u32,
                (src >> 32) as u32,
                dst as u32,
                (dst >> 32) as u32,
            ]);
            // Pad other 4 engines with 3 qman_nop (6 words) to match exact program_bytes.
            for _ in 0..3 {
                other.extend_from_slice(&qman_nop());
            }
        }
        eng0.extend_from_slice(&msg_long);
        other.extend_from_slice(&msg_long);
        assert_eq!(eng0.len(), other.len());
        let program_bytes = (eng0.len() * 4) as u32;
        assert!(program_bytes.is_multiple_of(8));

        let ecb = build_edma_static_ecb(program_bytes);
        // Layout in one 4096 B page of hbm_shared:
        // [0..2048): 5 contiguous engine programs; [2048..3584): 6 x 256 B ECB chunks (1536 B).
        let page_va = self
            .shared
            .info
            .device_address
            .checked_add(page_index * 4096)
            .ok_or("shared page overflow")?;
        if page_va + 4096 > self.shared.info.device_address + self.shared.bytes {
            return Err("shared page out of range".into());
        }
        let mut page = vec![0u8; 4096];
        for i in 0..5usize {
            let src = if i == 0 { &eng0 } else { &other };
            let off = i * program_bytes as usize;
            for (dst, &w) in page[off..off + program_bytes as usize]
                .chunks_exact_mut(4)
                .zip(src)
            {
                dst.copy_from_slice(&w.to_le_bytes());
            }
        }
        for (dst, &w) in page[2048..2048 + ecb.len() * 4]
            .chunks_exact_mut(4)
            .zip(&ecb)
        {
            dst.copy_from_slice(&w.to_le_bytes());
        }
        self.upload(page_va, &page)?;

        let job = Job {
            group: Group::Edma,
            program: page_va,
            program_bytes,
            context: None,
            ecb: (page_va + 2048) as u32,
            per_engine: true,
            completions: self.compute_edma.num_completions,
        };
        let mut ccb = self.compute.builder()?;
        ccb.compute_lists_dispatch(
            self.compute.info.index,
            self.compute.completion(),
            &[(job, 1, 1)],
        )?;
        self.compute.publish(&self.core.api, ccb, 1)
    }

    /// Upload five equal-length per-engine static QMAN programs (`8..=8184 B` each,
    /// multiple of 8) plus their 6-chunk static ECB list into `hbm_shared` at
    /// `shared_offset` (4096-byte aligned), returning a reusable [`Job`] for
    /// [`Self::dispatch_compute_edma_job`].
    pub fn upload_compute_edma_programs(
        &mut self,
        shared_offset: u64,
        programs: &[Vec<u32>; 5],
    ) -> Result<Job> {
        let words = programs[0].len();
        if words == 0 || programs.iter().any(|p| p.len() != words) {
            return Err("compute_edma per-engine programs must be non-empty and equal length".into());
        }
        let program_bytes = u32::try_from(words * 4)?;
        if program_bytes >= (1 << 13) || !program_bytes.is_multiple_of(8) {
            return Err(format!(
                "compute_edma program_bytes {program_bytes} must be 8..=8184 and 8-byte aligned"
            )
            .into());
        }
        if !shared_offset.is_multiple_of(4096) {
            return Err(format!("shared_offset {shared_offset:#x} must be 4096-byte aligned").into());
        }
        let ecb = build_edma_static_ecb(program_bytes);
        let ecb_off = (5 * program_bytes as usize).next_multiple_of(256);
        let total_bytes = (ecb_off + ecb.len() * 4).next_multiple_of(4096);
        let page_va = self
            .shared
            .info
            .device_address
            .checked_add(shared_offset)
            .ok_or("shared_offset overflow")?;
        if shared_offset
            .checked_add(total_bytes as u64)
            .is_none_or(|end| end > self.shared.bytes)
        {
            return Err(format!(
                "compute_edma programs ({total_bytes} B at +{shared_offset:#x}) exceed hbm_shared ({} B)",
                self.shared.bytes
            )
            .into());
        }
        let mut buf = vec![0u8; total_bytes];
        for (i, prog) in programs.iter().enumerate() {
            let off = i * program_bytes as usize;
            for (dst, &w) in buf[off..off + program_bytes as usize]
                .chunks_exact_mut(4)
                .zip(prog)
            {
                dst.copy_from_slice(&w.to_le_bytes());
            }
        }
        for (dst, &w) in buf[ecb_off..ecb_off + ecb.len() * 4]
            .chunks_exact_mut(4)
            .zip(&ecb)
        {
            dst.copy_from_slice(&w.to_le_bytes());
        }
        self.upload(page_va, &buf)?;
        Ok(Job {
            group: Group::Edma,
            program: page_va,
            program_bytes,
            context: None,
            ecb: (page_va + ecb_off as u64) as u32,
            per_engine: true,
            completions: self.compute_edma.num_completions,
        })
    }

    /// Dispatch a previously uploaded `compute_edma` static [`Job`] onto `compute1`
    /// without waiting yet, returning its expected CG completion target.
    pub fn dispatch_compute_edma_job(&mut self, job: Job) -> Result<u64> {
        self.dispatch_compute_edma_chain(&[job])
    }

    /// Dispatch a chain of `1..=32` previously uploaded `compute_edma` static [`Job`]s
    /// back-to-back in ONE `compute1` CCB submission (zero host steps between jobs),
    /// returning the final CG completion target.
    pub fn dispatch_compute_edma_chain(&mut self, jobs: &[Job]) -> Result<u64> {
        if jobs.is_empty() || jobs.len() > 32 {
            return Err(format!("compute_edma job chain length {} out of range (1..=32)", jobs.len()).into());
        }
        let mut ccb = self.compute.builder()?;
        let stream_idx = self.compute.info.index;
        let cg = self.compute.completion();
        for &job in jobs {
            ccb.compute_lists_dispatch(stream_idx, cg, &[(job, 1, 1)])?;
        }
        self.compute
            .publish(&self.core.api, ccb, u32::try_from(jobs.len())?)
    }

    pub fn wait_compute_cg(&mut self, target: u64, timeout: Duration) -> Result<bool> {
        self.compute.wait_bounded(&self.core.api, target, timeout)
    }

    /// Wait for `target` during a teardown, also after SIGINT/SIGTERM.
    pub fn drain_compute_cg(&mut self, target: u64, timeout: Duration) -> Result<bool> {
        self.compute.wait_draining(&self.core.api, target, timeout)
    }

    /// 64-bit LBW addresses of `CP_FENCE3_RDATA_4` for all 5 stock `compute_edma` engines
    /// (D0.0, D0.1, D1.0, D1.1, D2.0; Tier B `dcore{0,1,2}_edma{0,1}_qm_regs.h`).
    pub fn compute_edma_fence3_addrs() -> [u64; 5] {
        compute_edma_fence3_addrs()
    }
}

/// Chunked STAGING loop helper: executes pieces `0..total_chunks` sequentially and
/// stops immediately at the first failed piece without submitting any later piece.
fn run_p2p_chunk_loop<F>(total_chunks: usize, mut step: F) -> std::result::Result<(), PdmaP2pError>
where
    F: FnMut(usize) -> std::result::Result<(), PdmaP2pError>,
{
    for idx in 0..total_chunks {
        step(idx)?;
    }
    Ok(())
}

/// Shared submit-and-drain state machine for PCIe P2P PDMA transfers.
///
/// Guarantees that EVERY error once `submit` has succeeded (or `submit` itself
/// returning `PostSubmit` after entering `scal_stream_submit`) is returned as
/// `PdmaP2pError::PostSubmit` — NEVER downgraded to `PreSubmit`. Does NOT check
/// `STOP_REQUESTED` mid-flight so `SIGTERM` never abandons a submitted copy.
fn run_p2p_submit_and_drain<C, S, P>(
    ctx: &mut C,
    stream: P2pStreamKind,
    ctx_label: &str,
    timeout: Duration,
    submit: S,
    mut poll_once: P,
) -> std::result::Result<Duration, PdmaP2pError>
where
    S: FnOnce(&mut C) -> std::result::Result<u64, PdmaP2pError>,
    P: FnMut(&mut C, u64) -> std::result::Result<bool, String>,
{
    let start = Instant::now();
    let target = submit(ctx)?;
    loop {
        match poll_once(ctx, target) {
            Ok(true) => return Ok(start.elapsed()),
            Ok(false) => {
                if start.elapsed() >= timeout {
                    return Err(PdmaP2pError::PostSubmit {
                        stream,
                        target,
                        reason: format!("{ctx_label} timeout after {timeout:?} (target={target})"),
                    });
                }
                std::hint::spin_loop();
            }
            Err(e) => {
                return Err(PdmaP2pError::PostSubmit {
                    stream,
                    target,
                    reason: format!("{ctx_label} post-submit wait error (target={target}): {e}"),
                });
            }
        }
    }
}

/// Build the 6-chunk (1536 B = 384 words) dynamic + 5 per-engine static ECB list
/// for stock `compute_edma` (matches `packets/engine.rs::ranked_lists(..., None, 5)`).
pub fn build_edma_static_ecb(program_bytes: u32) -> Vec<u32> {
    const CHUNK_WORDS: usize = 64;
    const LIST_START: u32 = (256 << 8) | (1 << 5);
    const NOP: u32 = 1;
    const SWITCH: u32 = 1 << 8;
    const ALL: u32 = 0xfe;

    let mut out = Vec::with_capacity(6 * CHUNK_WORDS);
    // Dynamic chunk: hand off directly to static list.
    out.extend([LIST_START, NOP | SWITCH]);
    let pad = CHUNK_WORDS - out.len() % CHUNK_WORDS - 1;
    out.push(NOP | ((pad as u32) << 9));
    out.resize(out.len() + pad, 0);
    for i in 0..5u32 {
        let desc = 5 | (ALL << 8) | (program_bytes << 16) | (1 << 29);
        out.extend([LIST_START, desc, i * program_bytes, NOP | SWITCH]);
        let pad = CHUNK_WORDS - out.len() % CHUNK_WORDS - 1;
        out.push(NOP | ((pad as u32) << 9));
        out.resize(out.len() + pad, 0);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_detached_card_leaves_nothing_to_free() {
        let handle = |n: usize| ptr::without_provenance_mut(n);
        let (mut fd, mut scal, mut buffers) = (7, handle(8), vec![handle(16), handle(24)]);
        let taken = detach(&mut fd, &mut scal, &mut buffers);
        assert_eq!(taken, (7, handle(8), vec![handle(16), handle(24)]));
        // These are the three conditions under which Drop calls the driver.
        assert!(fd < 0 && scal.is_null() && buffers.is_empty());
    }

    #[test]
    fn nic_wtd_override_json_replaces_only_scaleup_nic_and_adds_16_sobs() {
        let text = std::str::from_utf8(NIC_WTD_CONFIG).unwrap();
        let replaces: Vec<_> = text
            .lines()
            .filter(|l| l.contains("\"op\":\"replace\""))
            .collect();
        assert_eq!(replaces.len(), 1);
        assert!(replaces[0].contains("/gaudi2/cores/engine_clusters/6/binary_name"));
        assert!(replaces[0].contains("eng_g2cf_nic_scale_up"));
        assert!(text.contains("\"base_index\":512,\"name\":\"g2cf_sos\",\"size\":16"));
        assert!(text.contains("\"base_index\":640,\"name\":\"g2cf_monitors\",\"size\":24"));
        assert!(text.contains("\"value\":\"eng_nic_scale_out\""));
        assert!(text.contains("\"value\":\"eng_edma_cmpt\""));
    }

    #[test]
    fn compute_edma_ecb_and_fence3_addresses_match_hardware_layout() {
        let ecb = build_edma_static_ecb(48);
        assert_eq!(ecb.len(), 6 * 64);
        // Dynamic chunk starts with LIST_START (256 B) and NOP|SWITCH.
        assert_eq!(ecb[0], (256 << 8) | (1 << 5));
        assert_eq!(ecb[1], 1 | (1 << 8));
        // Engine 0..4 static chunks use consecutive 48-byte offsets.
        for i in 0..5usize {
            let chunk = &ecb[(1 + i) * 64..(2 + i) * 64];
            assert_eq!(chunk[0], (256 << 8) | (1 << 5));
            assert_eq!(chunk[2], (i * 48) as u32);
            assert_eq!(chunk[3], 1 | (1 << 8));
        }
        assert_eq!(
            NicCard::compute_edma_fence3_addrs(),
            [
                0x1000_007f_fc1c_a2dc,
                0x1000_007f_fc1d_a2dc,
                0x1000_007f_fc3c_a2dc,
                0x1000_007f_fc3d_a2dc,
                0x1000_007f_fc5c_a2dc,
            ]
        );
        // Verify Ccb::compute_lists_dispatch encodes a static per-engine Group::Edma job cleanly.
        let mut ccb = Ccb::new(0, 256, 64).unwrap();
        let page_va = 0x1001_5000_5000_0000u64;
        let job = Job {
            group: Group::Edma,
            program: page_va,
            program_bytes: 48,
            context: None,
            ecb: (page_va + 2048) as u32,
            per_engine: true,
            completions: 5,
        };
        let cg = Completion {
            index: COMPUTE_INDEX,
            tdr: false,
            force_order_inc: 0,
        };
        assert!(ccb.compute_lists_dispatch(COMPUTE_INDEX, cg, &[(job, 1, 1)]).is_ok());
        assert!(!ccb.finish().unwrap().is_empty());
    }

    #[test]
    fn pcie_p2p_submit_and_drain_classifies_every_post_submit_error() {
        let mut dummy = ();
        // 1. Pre-submit failure stays PreSubmit (0 polls).
        let mut polled = false;
        let r = run_p2p_submit_and_drain(
            &mut dummy,
            P2pStreamKind::ReadTx,
            "test",
            Duration::from_millis(5),
            |_| Err(PdmaP2pError::PreSubmit("bad ccb".into())),
            |_, _| {
                polled = true;
                Ok(true)
            },
        );
        assert!(matches!(r, Err(PdmaP2pError::PreSubmit(_))));
        assert!(!polled);

        // 2. scal_stream_submit failure stays PostSubmit (0 polls).
        let r = run_p2p_submit_and_drain(
            &mut dummy,
            P2pStreamKind::ReadTx,
            "test",
            Duration::from_millis(5),
            |_| {
                Err(PdmaP2pError::PostSubmit {
                    stream: P2pStreamKind::ReadTx,
                    target: 11,
                    reason: "scal_stream_submit returned -1".into(),
                })
            },
            |_, _| {
                polled = true;
                Ok(true)
            },
        );
        assert!(matches!(
            r,
            Err(PdmaP2pError::PostSubmit {
                stream: P2pStreamKind::ReadTx,
                target: 11,
                ..
            })
        ));
        assert!(!polled);

        // 3. Non-timeout wait or cg_get_info error becomes PostSubmit (NEVER PreSubmit!).
        let r = run_p2p_submit_and_drain(
            &mut dummy,
            P2pStreamKind::WriteRx,
            "test",
            Duration::from_millis(50),
            |_| Ok(42),
            |_, _| Err("scal_completion_group_get_infoV3 returned -5".into()),
        );
        assert!(matches!(
            r,
            Err(PdmaP2pError::PostSubmit {
                stream: P2pStreamKind::WriteRx,
                target: 42,
                ..
            })
        ));

        // 4. Timeout becomes PostSubmit (NEVER PreSubmit!).
        let r = run_p2p_submit_and_drain(
            &mut dummy,
            P2pStreamKind::ReadTx,
            "test",
            Duration::from_millis(2),
            |_| Ok(7),
            |_, _| Ok(false),
        );
        assert!(matches!(
            r,
            Err(PdmaP2pError::PostSubmit {
                stream: P2pStreamKind::ReadTx,
                target: 7,
                ..
            })
        ));

        // 5. Normal retirement returns Ok(Duration).
        let mut ticks = 0;
        let r = run_p2p_submit_and_drain(
            &mut dummy,
            P2pStreamKind::ReadTx,
            "test",
            Duration::from_millis(50),
            |_| Ok(9),
            |_, t| {
                assert_eq!(t, 9);
                ticks += 1;
                Ok(ticks >= 3)
            },
        );
        assert!(r.is_ok());
        assert_eq!(ticks, 3);
    }

    #[test]
    fn pcie_p2p_staging_chunk_loop_stops_at_first_failed_piece() {
        // Simulate a 16 MiB (2 x 8 MiB STAGING_BYTES) upload/download where chunk 0
        // fails after submit -> chunk 1 MUST NOT be submitted.
        let mut ran = Vec::new();
        let res = run_p2p_chunk_loop(2, |idx| {
            ran.push(idx);
            if idx == 0 {
                Err(PdmaP2pError::PostSubmit {
                    stream: P2pStreamKind::ReadTx,
                    target: 3,
                    reason: "chunk 1/2 timeout".into(),
                })
            } else {
                Ok(())
            }
        });
        assert_eq!(ran, vec![0], "must stop immediately at first failed chunk");
        assert!(matches!(
            res,
            Err(PdmaP2pError::PostSubmit {
                stream: P2pStreamKind::ReadTx,
                target: 3,
                ..
            })
        ));
    }

    #[test]
    fn nic_dccm_targeted_prog_readers_match_full_structs() {
        let mut buf = vec![0u32; ENGINE_ARC_DCCM_SIZE as usize / 4];
        // Populate distinctive non-zero words across Ctrl, ProgCtrl, and ProgDirEntry[7].
        let ctrl = n::Ctrl {
            state: n::READY,
            fault: 0x0000_00a5,
            ..n::Ctrl::default()
        };
        let ctrl_words: [u32; 32] = unsafe { std::mem::transmute(ctrl) };
        buf[n::CTRL as usize / 4..][..32].copy_from_slice(&ctrl_words);

        let pc = prog::ProgCtrl {
            arm: 0x1111_0001,
            issued: 0x2222_0002,
            complete: 0x3333_0003,
            active_prog: 7,
            active_gen: 0x4444_0004,
            last_reg_gen: 0x5555_0005,
            completed_exchanges: 256,
            prog_runs: 19,
            pulses_lo: 0x89ab_cdef,
            pulses_hi: 0x0000_0012,
            wqe_index: 41,
            active_qpn: 0x0123,
            abort_ack: 3,
            state: prog::PROG_STATE_RUNNING,
            last_marker: 0x0077_0088,
            wait_polls: 99,
        };
        let pc_words: [u32; 16] = unsafe { std::mem::transmute(pc) };
        buf[PROG_CTRL as usize / 4..][..16].copy_from_slice(&pc_words);

        let dir = prog::ProgDirEntry {
            prog_gen: 0x6666_0006,
            valid: 1,
            count: 512,
            hbm_lo: 0x5000_8000,
            crc32: 0xdead_beef,
            mon_row: 787,
            trig_sob_base: prog::PROG_TRIG_LANE0_LBW,
            waiter_packed: 0,
        };
        let dir_words: [u32; 8] = unsafe { std::mem::transmute(dir) };
        buf[(PROG_DIR as usize + 7 * 32) / 4..][..8].copy_from_slice(&dir_words);

        // Wrap in ManuallyDrop so Drop::munmap never runs on our test Vec.
        let map = std::mem::ManuallyDrop::new(NicDccmMap {
            base: NonNull::new(buf.as_mut_ptr()).unwrap(),
            length: buf.len() * 4,
            hw_port: 19,
            arc_id: 64,
        });
        assert_eq!(map.read_ctrl_status(), (n::READY, 0x0000_00a5));
        assert_eq!(map.read_ctrl_fault(), 0x0000_00a5);
        assert_eq!(map.read_prog_ctrl(), pc);
        assert_eq!(
            map.read_prog_idle_snapshot(),
            (pc.arm, pc.complete, pc.state, pc.pulses())
        );
        assert_eq!(map.read_prog_run_status(), (pc.issued, pc.state));
        assert_eq!(
            map.read_prog_armed_status(),
            (pc.issued, pc.active_prog, pc.active_gen, pc.state)
        );
        assert_eq!(map.read_prog_done_status(), (pc.complete, pc.state));
        assert_eq!(
            map.read_prog_completion_counts(),
            (pc.completed_exchanges, pc.pulses())
        );
        assert_eq!(map.read_prog_dir_entry(7), dir);
        assert_eq!(map.read_prog_dir_header(7), (dir.prog_gen, dir.valid));
    }

    #[test]
    fn joined_override_classifies_standard_and_224_mib_wide_configs() {
        use super::super::ownership::{
            COMBINED_NET_CONFIG, COMPUTE_NET_CONFIG, COMPUTE_NET_WIDE_CONFIG, MME_SRAM_NET_CONFIG,
            MME_SRAM_NET_WIDE_CONFIG,
        };
        for cards in [1usize, 2, 4, 8] {
            assert_eq!(
                classify_joined_override(cards, COMPUTE_NET_CONFIG).unwrap(),
                JoinedImages {
                    compact: false,
                    sram_b: false,
                    wide: false,
                }
            );
            assert_eq!(
                classify_joined_override(cards, COMPUTE_NET_WIDE_CONFIG).unwrap(),
                JoinedImages {
                    compact: false,
                    sram_b: false,
                    wide: true,
                }
            );
            assert_eq!(
                classify_joined_override(cards, MME_SRAM_NET_CONFIG).unwrap(),
                JoinedImages {
                    compact: true,
                    sram_b: false,
                    wide: false,
                }
            );
            assert_eq!(
                classify_joined_override(cards, MME_SRAM_NET_WIDE_CONFIG).unwrap(),
                JoinedImages {
                    compact: true,
                    sram_b: false,
                    wide: true,
                }
            );
            // Non-joined or unpinned overrides fail closed.
            assert!(classify_joined_override(cards, COMBINED_NET_CONFIG).is_err());
            assert!(classify_joined_override(cards, b"[]").is_err());
            // Tampering 224 -> 256 fails closed via ownership allowlist.
            let bad_wide = String::from_utf8(COMPUTE_NET_WIDE_CONFIG.to_vec())
                .unwrap()
                .replace("\"value\":224", "\"value\":256");
            assert!(classify_joined_override(cards, bad_wide.as_bytes()).is_err());
        }
        // Joined MME digest classification accepts both Reports and SRAM-B images.
        assert!(!joined_mme_is_sram_b(crate::runtime::MME_REPORTS_DEFAULT).unwrap());
        assert!(joined_mme_is_sram_b(crate::runtime::MME_SRAM_B).unwrap());
        assert!(joined_mme_is_sram_b(crate::runtime::MME_SRAM_B_64).is_err());
        assert!(joined_mme_is_sram_b("0000").is_err());
    }
}
