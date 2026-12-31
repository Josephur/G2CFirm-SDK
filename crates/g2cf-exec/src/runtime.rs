// SPDX-License-Identifier: MIT OR Apache-2.0
//! Single-context SCAL owner for the Gaudi 2 compute scheduler. All handles
//! and mappings belong to one Device. No packet is sent during discovery.
//!
//! # Process signals
//!
//! The vendor loader can replace SIGINT, SIGTERM and SIGPIPE dispositions
//! during preflight, failed startup or a later session. A server can lose
//! its shutdown notification or fail on a disconnected client. Register
//! [`install_signal_restore_hook`] before first use to reapply your own policy
//! after loader and device operations, including cleanup. Without a hook,
//! restore your handlers on both success and failure, before entering any
//! long-running owner callback and after the owner returns or is dropped.

pub use crate::scal::{install_signal_restore_hook, signal_restore_status};

mod clock;
pub mod collective;
mod compute;
mod peer;
pub use peer::{probe_dmabuf, probe_p2p};
#[cfg(all(test, target_env = "gnu", not(target_feature = "crt-static")))]
#[path = "../tests/signal_restore/cases.rs"]
mod signal_restore;
mod worker_images;
pub use compute::bf16_silu::bf16_silu_test;
pub use compute::fp32::{
    Fp8Binding, Fp8Output, Fp8Request, Fp32Binding, Fp32Request, Memory, fp8_gemm, fp8_preflight,
    fp8_sweep, fp32_batch, fp32_sweep,
};
pub use compute::lookup::{PreparedTpc, TpcContext};
pub use compute::mixed::graph as scheduler_graph;
pub use compute::mixed::program as scheduler_program;
pub use compute::mixed::{
    MixedTrial, scheduler_mixed, scheduler_mixed_audit, scheduler_mixed_preflight,
    scheduler_mixed_steps, typed_tpc, typed_tpc_preflight,
};
pub use compute::mme::{
    MmeLayout, MmeOutput, MmeTrain, mme_check, mme_preflight, mme_train, mme_v1_check,
    mme_v1_offline, mme_v1_preflight,
};
pub use compute::mme::{compact_sram_b_check, compact_sram_b_offline};
pub use compute::native::{
    bf16 as native_bf16, compiler as native_compiler, native_bench, native_check, native_tpc,
    quant as native_quant,
};
pub use compute::special::{special_check, special_test};
pub use compute::vlm::{dag_vlm_test, dag_vlm_train_test, dag_vlm_window_test, special_vlm_test};
mod control;
pub mod coresight;
pub mod custom;
pub mod dag;
mod edma;
pub mod pdma;
mod pinned;
pub mod rot;
mod sched;
mod submit;
mod sync;
pub mod topology;
use crate::arena::{Arena, SRAM_BYTES, Span};
use crate::scal::{
    self, Api, BufferInfo, ClusterInfo, CompletionGroupInfoV3, Handle, PoolInfo, StreamInfo,
};
use std::{
    cell::Cell,
    env,
    ffi::CStr,
    fs,
    path::Path,
    ptr,
    sync::{Arc, OnceLock},
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const CCB: u64 = 64 << 10;
const STAGING: u64 = 8 << 20;
const COMPUTE_INDEX: u32 = 1;
const MME_REPORTS_DEFAULT: &str = "dca3b85620811966ad48de8a38e012b0b15af9c268b9440633087f37a33fda00";
const MME_SRAM_B: &str = "26d0a54ac45332447ad3ac15ba38553566539019c040168747dc87fdc6147993";
// Without G2CF_MME_EARLY_END and with 64 pitched rows.
const MME_SRAM_B_64: &str = "bbd277507535dece55d1e35405271544efadf85b8a5c35acad4599891294a713";
const CONFIG: &[u8] = include_bytes!("../full-sram.json");
const STOCK_SRAM_CONFIG: &[u8] = include_bytes!("../stock-sram.json");
// The same patches with `hbm_shared` raised from 128 to 224 MiB.
const WIDE_CONFIG: &[u8] = include_bytes!("../full-sram-wide.json");
const STOCK_SRAM_WIDE_CONFIG: &[u8] = include_bytes!("../stock-sram-wide.json");
const MME_SRAM_WIDE_CONFIG: &[u8] = include_bytes!("../mme-sram-wide.json");

fn check(action: &str, status: i32) -> Result<()> {
    if status == scal::SCAL_SUCCESS {
        Ok(())
    } else {
        Err(format!("{action} returned {status}").into())
    }
}

fn holder_matches(record: &str, owner: &str) -> bool {
    !owner.is_empty()
        && record
            .lines()
            .filter_map(|l| l.strip_prefix("owner="))
            .eq([owner])
}

pub(crate) fn lease() -> Result<()> {
    let owner = env::var("GAUDI_CARD_OWNER")?;
    let dir = env::var_os("GAUDI_CARDLOCK_DIR").ok_or("no card queue directory")?;
    if !holder_matches(&fs::read_to_string(Path::new(&dir).join("holder"))?, &owner) {
        return Err("exclusive gaudi-card lease required".into());
    }
    Ok(())
}

#[derive(Copy, Clone)]
enum Images<'a> {
    Stock,
    StockSram,
    Rot,
    RotQueue(rot::QueueProfile),
    Pdma(pdma::Workers),
    PdmaTxReceipt,
    Collective(collective::Profile),
    Mme(MmeLayout),
    MmeV1,
    DagCompactMme,
    DagCompactReports,
    DagCompactSramB,
    Tpc,
    Edma,
    Scheduler,
    Mixed,
    MixedTyped,
    SchedulerGraph,
    SchedulerProgram,
    SchedulerProgramSram,
    CustomProgram(&'a custom::Trusted<'a>),
    CustomDag(&'a custom::TrustedDag<'a>),
}

impl Images<'_> {
    fn dag_mme(self) -> Option<crate::firmware::MmeImage> {
        use crate::firmware::MmeImage;
        match self {
            Self::DagCompactMme => Some(MmeImage::Compact),
            Self::DagCompactReports => Some(MmeImage::Reports),
            Self::DagCompactSramB => Some(MmeImage::SramB),
            Self::CustomDag(policy) => policy.mme(),
            _ => None,
        }
    }

    /// The private storage a DAG session needs with these images.
    fn storage(self) -> dag::Storage {
        dag::Storage::new(self.dag_mme().is_some())
    }
}

fn check_image(dir: &Path, name: &str, digests: &[&'static str]) -> Result<&'static str> {
    if !dir.is_absolute() || dir.to_string_lossy().contains(';') {
        return Err("expected one absolute image directory".into());
    }
    let image = dir.join(name);
    if !fs::symlink_metadata(&image)?.is_file() {
        return Err("expected private image file".into());
    }
    let out = crate::host::output("sha256sum", &[image.as_os_str()])?;
    if !out.success {
        return Err(format!("unexpected digest for {name}").into());
    }
    let got = out.stdout.split(|&b| b == b' ').next();
    digests
        .iter()
        .copied()
        .find(|pin| got == Some(pin.as_bytes()))
        .ok_or_else(|| format!("unexpected digest for {name}").into())
}

type ImagePin = (&'static str, &'static [&'static str]);

const ROT_PIN: ImagePin = (
    "eng_g2cf_rot.bin",
    &["8df0b4fe5b0c35c19947d2f417e0ca9b9baf51aad0affabb1c9c2b8d32206897"],
);

const ROT_QUEUE_PIN: ImagePin = (
    "eng_g2cf_rot.bin",
    &["32a593b1df5b8c3c5ad14ee93c47186241d9216b4a59b226eabf64be503440fb"],
);

const ROT_AXES_PIN: ImagePin = (
    "eng_g2cf_rot_axes.bin",
    &["3b310ac5c72b943b5c5a31b43d2b2e60ceaf0771395a9f6272109c4fae4970d2"],
);

fn check_images(expected: &[u8], pins: &[ImagePin]) -> Result<()> {
    check_images_matched(expected, pins).map(|_| ())
}

fn check_images_matched(expected: &[u8], pins: &[ImagePin]) -> Result<Vec<&'static str>> {
    let value =
        crate::host::library_env("HABANA_SCAL_BIN_PATH").ok_or("no private image directory")?;
    let dir = Path::new(&value);
    let cfg = crate::host::library_env("SCAL_CFG_OVERRIDE_PATH").ok_or("no SCAL override")?;
    if crate::host::library_env("HABANA_SCAL_DEBUG_BIN_PATH").is_some()
        || fs::read(cfg)? != expected
    {
        return Err("unexpected Stage 5 configuration".into());
    }
    let mut matched = Vec::with_capacity(pins.len());
    for &(name, digests) in pins {
        matched.push(check_image(dir, name, digests)?);
    }
    // Only unchanged stock symlinks may accompany the audited images.
    for item in fs::read_dir(dir)? {
        let item = item?;
        let n = item.file_name();
        if !pins.iter().any(|&(name, _)| n == name)
            && (!item.file_type()?.is_symlink()
                || fs::read_link(item.path())? != Path::new("/opt/habanalabs/engines_fw").join(&n))
        {
            return Err("unexpected file in private image directory".into());
        }
    }
    Ok(matched)
}

fn expected_sram_bytes(images: Images) -> u64 {
    if matches!(
        images,
        Images::Mme(_) | Images::MmeV1 | Images::StockSram | Images::Rot | Images::RotQueue(_)
    ) || matches!(images, Images::Collective(profile) if !profile.local())
    {
        SRAM_BYTES - crate::arena::SCAL_BARRIER_BYTES
    } else {
        SRAM_BYTES
    }
}

fn check_stock_override(
    bin_set: bool,
    debug_set: bool,
    cfg_bytes: Option<&[u8]>,
    expected: &[u8],
    name: &str,
) -> Result<()> {
    if bin_set || debug_set {
        return Err("direct benchmark requires stock engine image paths".into());
    }
    let bytes = cfg_bytes.ok_or_else(|| format!("set SCAL_CFG_OVERRIDE_PATH to {name}"))?;
    if bytes != expected {
        return Err("unrecognized SCAL override".into());
    }
    Ok(())
}

/// Exact SCAL override bytes for a plain DAG session with the selected MME image.
///
/// Write the bytes unchanged to the file named by `SCAL_CFG_OVERRIDE_PATH`
/// before opening the session. Set `wide` to enlarge the shared command pool.
/// For example, use `MmeImage::Reports` with `DagSession::open_compact_mme_reports`
/// or `MmeImage::SramB` with `DagSession::open_compact_mme_sram_b`.
/// This does not stage firmware, change the environment or open a device.
pub fn dag_override(image: crate::firmware::MmeImage, wide: bool) -> &'static [u8] {
    use crate::firmware::MmeImage;
    match image {
        MmeImage::Compact | MmeImage::Reports | MmeImage::SramB => {
            if wide {
                MME_SRAM_WIDE_CONFIG
            } else {
                include_bytes!("../mme-sram.json")
            }
        }
    }
}

/// Exact SCAL override bytes for a joined multi-card exchange session.
///
/// Write the bytes unchanged to the file named by `SCAL_CFG_OVERRIDE_PATH`
/// before [`dag::DagSession::open_exchange`] or
/// [`dag::DagSession::open_exchange_for_scale`]. Set `compact` for the pinned
/// Compact/Reports or SRAM-B MME image and `wide` to enlarge `hbm_shared` from
/// 128 MiB to 224 MiB inside `ARC_REGION5_HBM1`.
pub fn exchange_override(compact: bool, wide: bool) -> &'static [u8] {
    use collective::ownership::{
        COMPUTE_NET_CONFIG, COMPUTE_NET_WIDE_CONFIG, MME_SRAM_NET_CONFIG, MME_SRAM_NET_WIDE_CONFIG,
    };
    match (compact, wide) {
        (false, false) => COMPUTE_NET_CONFIG,
        (false, true) => COMPUTE_NET_WIDE_CONFIG,
        (true, false) => MME_SRAM_NET_CONFIG,
        (true, true) => MME_SRAM_NET_WIDE_CONFIG,
    }
}

/// Exact SCAL override bytes for a stock-image session that owns the whole SRAM.
///
/// Write the bytes unchanged to the file named by `SCAL_CFG_OVERRIDE_PATH`
/// before [`stock_sram_preflight`] or such a session. Set `wide` to enlarge the
/// shared command pool. This does not change the environment or open a device.
pub fn stock_sram_override(wide: bool) -> &'static [u8] {
    if wide {
        STOCK_SRAM_WIDE_CONFIG
    } else {
        STOCK_SRAM_CONFIG
    }
}

/// The variant of a DAG override with the larger `hbm_shared` pool.
fn wide_override(images: Images) -> Option<&'static [u8]> {
    match images {
        Images::Stock => Some(WIDE_CONFIG),
        Images::StockSram => Some(STOCK_SRAM_WIDE_CONFIG),
        Images::DagCompactMme | Images::DagCompactReports | Images::DagCompactSramB => {
            Some(MME_SRAM_WIDE_CONFIG)
        }
        _ => None,
    }
}

fn read_override() -> Result<Option<Vec<u8>>> {
    match crate::host::library_env("SCAL_CFG_OVERRIDE_PATH") {
        Some(path) => Ok(Some(fs::read(path)?)),
        None => Ok(None),
    }
}

/// Either the wide variant, if exactly that one is selected, or `expected`.
fn select_override<'a>(images: Images, cfg: Option<&[u8]>, expected: &'a [u8]) -> &'a [u8] {
    wide_override(images)
        .filter(|&wide| cfg == Some(wide))
        .unwrap_or(expected)
}

/// Refuse a fixed arena that the selected override can never supply, before
/// any device open. The live pool is still checked at allocation.
fn check_fixed_arena(images: Images, shared_bytes: u64, cfg: Option<&[u8]>) -> Result<()> {
    let limit = images.storage().shared_limit(false);
    let (wide, needs) = match images {
        // Device::open compares the active override with this plan.
        Images::CustomDag(policy) => (policy.wide_shared(), "a deployment with set_wide_shared"),
        _ => (
            wide_override(images).is_some_and(|wide| cfg == Some(wide)),
            if images.dag_mme().is_some() {
                "the mme-sram-wide.json SCAL override"
            } else {
                "the full-sram-wide.json or stock-sram-wide.json SCAL override"
            },
        ),
    };
    if shared_bytes <= limit || wide {
        return Ok(());
    }
    Err(format!("shared HBM capacity {shared_bytes} exceeds {limit} and needs {needs}").into())
}

fn validate_environment(images: Images) -> Result<()> {
    let image: Option<(&[u8], &str, &[&str])> = match images {
        Images::CustomProgram(trusted) => return trusted.check(),
        Images::CustomDag(trusted) => return trusted.check(),
        Images::Mixed
        | Images::MixedTyped
        | Images::SchedulerGraph
        | Images::SchedulerProgram
        | Images::SchedulerProgramSram => {
            return worker_images::check(images);
        }
        Images::Stock | Images::StockSram => None,
        Images::Pdma(workers) => return workers.check(),
        Images::PdmaTxReceipt => return pdma::check_receipt_images(),
        Images::Collective(profile) => return profile.check(),
        Images::Rot => Some((include_bytes!("../rot.json"), ROT_PIN.0, ROT_PIN.1)),
        Images::RotQueue(rot::QueueProfile::Axes) => Some((
            include_bytes!("../rot-axes.json"),
            ROT_AXES_PIN.0,
            ROT_AXES_PIN.1,
        )),
        Images::RotQueue(rot::QueueProfile::QuarterTurns) => Some((
            include_bytes!("../rot.json"),
            ROT_QUEUE_PIN.0,
            ROT_QUEUE_PIN.1,
        )),
        Images::Mme(layout) => Some((
            include_bytes!("../mme.json"),
            "eng_g2cf_mme.bin",
            layout.pins(),
        )),
        Images::MmeV1 => Some((
            include_bytes!("../mme.json"),
            "eng_g2cf_mme.bin",
            &[
                MME_REPORTS_DEFAULT,
                MME_SRAM_B,
                MME_SRAM_B_64,
                "41871b32a9e25e3dc91cbabb142bc327bf2eabbcb027b2291a9e026e52917e78",
                "abcfd127b63ac2b985c24cb216f023143fa94d4f27f7c113450822e39751ba05",
                "fdb30fb85985d78f8e42a6d8ee955c420d2b8a70a92256c6c5c5d4b9d8fa3797",
                worker_images::COMPACT,
                compute::mme::CURRENT,
                compute::mme::LEGACY,
                "94fb77845f2e5a23443d950b8314be0df42c25642f3727c142c85ce34973e506",
                "ff0373702979000347be001e8e23f8721648cb4aeb4d15c769dac179d762419c",
                "645661f15496ea5d652f0845f41354b6336c33255eb4c684fb3a76c38275585c",
                "31d2ed263eed0dcb50c8677b93abf11983bd559a4ffc27a0ddf2a50fdda25a8f",
                "eb97c311e8fab444fc061b9aa6c33b319b7c62da64b9dc8256a6fd94cd434506",
                "6607b9e1911ac06528fed9d7e7a7f79ceb7ac72954a9e3ef1698615feaadcbf7",
                "a4b305f4ca1ef57a73af2c7d13889b5bb3c4496629334d494ff2a6bf68c95d0e",
            ],
        )),
        Images::DagCompactMme => Some((
            include_bytes!("../mme-sram.json"),
            "eng_g2cf_mme.bin",
            // Only the MME is overridden here. Keep the mixed-image sets independent.
            &[compute::mme::CURRENT, worker_images::COMPACT],
        )),
        Images::DagCompactSramB => Some((
            include_bytes!("../mme-sram.json"),
            "eng_g2cf_mme.bin",
            &[MME_SRAM_B, MME_SRAM_B_64],
        )),
        Images::DagCompactReports => Some((
            include_bytes!("../mme-sram.json"),
            "eng_g2cf_mme.bin",
            &[
                // Unified default (arc-2026.09 GCC 16.2 -O2, 128-byte table lines,
                // G2CF_MME_ASM_ECB=1, G2CF_MME_PROFILES=1, G2CF_MME_EARLY_END=1):
                // G2R1 + paired ECB + direct-offset + deferred passthrough waits +
                // G2P1 retained profiles + early end of Compact lists.
                MME_REPORTS_DEFAULT,
                // The same without profiles (G2CF_MME_PROFILES=0).
                "41871b32a9e25e3dc91cbabb142bc327bf2eabbcb027b2291a9e026e52917e78",
                // The default without the early end (G2CF_MME_EARLY_END=0).
                "abcfd127b63ac2b985c24cb216f023143fa94d4f27f7c113450822e39751ba05",
                // Neither profiles nor the early end.
                "fdb30fb85985d78f8e42a6d8ee955c420d2b8a70a92256c6c5c5d4b9d8fa3797",
                // Prior GCC 13.1 -O2 / 128-byte C builds (G2CF_MME_ASM_ECB=0):
                // with profiles (94fb7784) and without profiles (ff037370).
                "94fb77845f2e5a23443d950b8314be0df42c25642f3727c142c85ce34973e506",
                "ff0373702979000347be001e8e23f8721648cb4aeb4d15c769dac179d762419c",
                // Legacy -Os / 64-byte table-line builds:
                // G2R1 with serial, paired first ECB reads, paired + direct nonzero wd_seq_start,
                // and paired + direct nonzero wd_seq_start + passthrough WAIT_VIRT_TPC_SOB elision.
                "645661f15496ea5d652f0845f41354b6336c33255eb4c684fb3a76c38275585c",
                "31d2ed263eed0dcb50c8677b93abf11983bd559a4ffc27a0ddf2a50fdda25a8f",
                "eb97c311e8fab444fc061b9aa6c33b319b7c62da64b9dc8256a6fd94cd434506",
                "6607b9e1911ac06528fed9d7e7a7f79ceb7ac72954a9e3ef1698615feaadcbf7",
                // Legacy -Os / 64-byte direct-offset with the optional G2P1 retained profile selector.
                "a4b305f4ca1ef57a73af2c7d13889b5bb3c4496629334d494ff2a6bf68c95d0e",
            ],
        )),
        Images::Tpc => Some((
            include_bytes!("../tpc.json"),
            "eng_g2cf_tpc.bin",
            &[
                "6dd5bd31380350fb9ece000eb6eabb7aea88aaa3719d2de91c55c7c39b8bf6f2",
                "34fda775ab09be8e554d4a7103b1854d5351112b6b62d88f826092df982c974e",
            ],
        )),
        Images::Scheduler => Some((
            include_bytes!("../sched.json"),
            "sched_g2cf_cmpt.bin",
            &[
                "20069c73cd753161fb4d0f5d32e307778c32f77c486c3ab4399eceb5f4bf75a0",
                "c675f34e09a3e086e3b4ebbcf96fb1931270cd2135a7bca057d2b9ed780d6a0b",
            ],
        )),
        Images::Edma => Some((
            include_bytes!("../edma.json"),
            "eng_g2cf_edma.bin",
            &[
                "4a734adad19968c0b0af7c7ae5d50d2a02970930328c2ec329e2e2552d0ec009",
                "89032636a1af6f96680ded862823f15288d7d04b114b1145aae06c3299928f67",
            ],
        )),
    };
    let cfg = read_override()?;
    if let Some((expected, name, digest)) = image {
        let expected = select_override(images, cfg.as_deref(), expected);
        return check_images(expected, &[(name, digest)]);
    }
    let (expected, name) = match images {
        Images::StockSram => (STOCK_SRAM_CONFIG, "stock-sram.json"),
        _ => (CONFIG, "full-sram.json"),
    };
    let bin_set = crate::host::library_env("HABANA_SCAL_BIN_PATH").is_some();
    let debug_set = crate::host::library_env("HABANA_SCAL_DEBUG_BIN_PATH").is_some();
    let expected = select_override(images, cfg.as_deref(), expected);
    check_stock_override(bin_set, debug_set, cfg.as_deref(), expected, name)
}

// Accepted vendor library builds, by SHA-256. SCAL ships as one binary. The
// thunk package compiles its bundled source at install time, so one package
// version has a different digest on each host. Both builds below come from
// habanalabs-thunk 1.24.2-481 and have run live.
const LIBRARIES: [(&str, &[&str]); 2] = [
    (
        "libscal.so",
        &["14f8b63e2592569a7b79ddd5215382d9ac959416f759bc34112e348343cccaa0"],
    ),
    (
        THUNK,
        &[
            "2ce07b127bdb39f558a7b8e90b98ea7e86a1e844be48203279dbe9bf51683628",
            "7c5823520b19228013c89d9440a48bab19da9f12f779765bd4c68519468b4bb4",
        ],
    ),
];
const THUNK: &str = "libhl-thunk.so";
// What `hlthunk_get_version` returns in both builds above (tier C, read from
// the files). Its source revision, behind the dash, is empty in them.
const THUNK_VERSION: &str = "1.24.2-";

static CALLER_THUNKS: OnceLock<Vec<String>> = OnceLock::new();

/// Accept further builds of `libhl-thunk.so` for the rest of this process, each
/// named by the lowercase hexadecimal SHA-256 of the complete file.
///
/// The vendor's package compiles this library when it is installed, so a
/// machine can have a build that this crate does not list. A refused session
/// names its digest. Call this once, before the first preflight or session,
/// and only with a digest that the machine's owner vouches for. Without it,
/// only the listed builds are accepted. There is no such choice for
/// `libscal.so`.
///
/// **The digest is the trust.** A build named here must also report the version
/// text of the listed builds and export every function this crate calls. Both
/// answers come from the library itself, which is loaded by then, so they
/// protect against a wrong version and not against a modified file.
pub fn accept_thunk_builds(sha256: &[&str]) -> Result<()> {
    if let Some(bad) = sha256.iter().find(|digest| !is_sha256(digest)) {
        return Err(format!("not a lowercase hexadecimal SHA-256: {bad:?}").into());
    }
    CALLER_THUNKS
        .set(sha256.iter().map(|&digest| digest.to_owned()).collect())
        .map_err(|_| format!("the accepted builds of {THUNK} are already set").into())
}

fn is_sha256(digest: &str) -> bool {
    digest.len() == 64
        && digest
            .bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

// `None` accepts. `thunk` is what a build of `libhl-thunk.so` says about
// itself: its version text, and whether it exports every function we call.
fn refuse_build(
    name: &str,
    digest: Option<&str>,
    listed: &[&str],
    caller: &[String],
    thunk: impl FnOnce() -> (String, std::result::Result<(), String>),
) -> Option<String> {
    let known = |digest: &str| listed.contains(&digest);
    if digest.is_some_and(known) {
        return None;
    }
    let mut why = format!(
        "unverified {name} build, check ABI and default configuration: SHA-256 {}",
        digest.unwrap_or("unavailable")
    );
    if name != THUNK {
        return Some(why);
    }
    let named = digest.is_some_and(|digest| caller.iter().any(|c| c == digest));
    let (version, exports) = thunk();
    if named && version == THUNK_VERSION && exports.is_ok() {
        return None;
    }
    why += &format!(
        ", {}, version text {version:?} (needs {THUNK_VERSION:?}), ",
        if named {
            "accepted by the caller"
        } else {
            "not accepted by the caller"
        }
    );
    why += &match exports {
        Ok(()) => "all functions exported".to_owned(),
        Err(missing) => format!("missing function {missing}"),
    };
    Some(why)
}

// The libraries that are mapped now have to be accepted builds.
pub(crate) fn check_builds(api: &Api, maps: &str) -> Result<()> {
    check_builds_with(api, maps, &LIBRARIES)
}

fn check_builds_with(api: &Api, maps: &str, libraries: &[(&str, &[&str])]) -> Result<()> {
    for &(name, listed) in libraries {
        let paths: std::collections::BTreeSet<_> = maps
            .lines()
            .filter_map(|l| l.split_whitespace().nth(5))
            .filter(|p| Path::new(p).file_name().is_some_and(|n| n == name))
            .collect();
        if paths.len() != 1 {
            return Err(format!("unexpected mapping for {name}: {paths:?}").into());
        }
        let sum = crate::host::output("sha256sum", &[paths.first().unwrap().as_ref()])?;
        let digest = std::str::from_utf8(&sum.stdout)
            .ok()
            .filter(|_| sum.success)
            .and_then(|line| line.split(' ').next())
            .filter(|digest| is_sha256(digest));
        let caller = CALLER_THUNKS.get().map_or(&[][..], Vec::as_slice);
        if let Some(why) = refuse_build(name, digest, listed, caller, || api.thunk_build()) {
            return Err(why.into());
        }
    }
    Ok(())
}

fn libraries() -> Result<Api> {
    let api = Api::load()?;
    let maps = fs::read_to_string("/proc/self/maps")?;
    if maps.contains("libSynapse.so") {
        return Err("unexpected Synapse mapping".into());
    }
    check_builds(&api, &maps)?;
    Ok(api)
}

// A library destructor can be the last code that changes dispositions.
// Check the latch after the owner and its API have both been dropped.
// Preserve a primary operation or cleanup error if one already exists.
fn after_unload<T>(owner: impl Sized, result: Result<T>) -> Result<T> {
    drop(owner);
    let value = result?;
    signal_restore_status()?;
    Ok(value)
}

fn check_libraries() -> Result<()> {
    after_unload(libraries()?, Ok(()))
}

/// Check the loader, ABI version pins and local SCAL patch without opening a card.
/// This can change SIGINT, SIGTERM and SIGPIPE even on failure.
/// See [install_signal_restore_hook] before the first preflight.
pub fn preflight() -> Result<()> {
    validate_environment(Images::Stock)?;
    check_libraries()
}

/// Check the loader, ABI version pins and stock-SRAM SCAL patch (`stock-sram.json`,
/// preserving `tpc_barrier_in_sram: true` and the top 2 KiB SCAL reservation) without
/// opening a card.
pub fn stock_sram_preflight() -> Result<()> {
    validate_environment(Images::StockSram)?;
    check_libraries()
}

/// Check the pinned SRAM B and pitched Compact image without opening a card.
pub fn dag_sram_b_preflight() -> Result<()> {
    validate_environment(Images::DagCompactSramB)?;
    check_libraries()
}

/// Check a pinned G2R1 image and the libraries without opening a card.
pub fn dag_report_preflight() -> Result<()> {
    validate_environment(Images::DagCompactReports)?;
    check_libraries()
}

/// Check the combined full-SRAM + pinned Compact MME (`caps 0x1ff`) override
/// (`mme-sram.json` or `mme-sram-wide.json`) and libraries without opening a card.
pub fn dag_compact_preflight() -> Result<()> {
    validate_environment(Images::DagCompactMme)?;
    check_libraries()
}

fn set_errno(value: std::ffi::c_int) {
    unsafe extern "C" {
        fn __errno_location() -> *mut std::ffi::c_int;
    }
    // SAFETY: Linux libc provides writable errno storage for this thread.
    unsafe { *__errno_location() = value };
}

// The driver needs a free 2 MiB host block for each context. After a large
// unload there can be none for a few seconds. In issue #87 an open one second
// after the first failure still failed and one a few seconds later worked.
// Five pauses cover 10 s. Each failed attempt logs a kernel allocation
// report, so use few attempts.
const OPEN_ATTEMPTS: u32 = 6;
const OPEN_PAUSE_SECS: i64 = 2;
const ENOMEM: i32 = 12;

/// Wait before the next open attempt. Return false when a stop request may be
/// waiting. A handled signal ends the pause, unlike in [std::thread::sleep].
/// A blocked SIGINT or SIGTERM stays pending for its owner.
fn pause_before_reopen(attempts: u32) -> bool {
    #[repr(C)]
    struct Timespec {
        seconds: i64,
        nanoseconds: i64,
    }
    // Linux glibc and musl both use 1024 bits for sigset_t.
    type SigSet = [u64; 16];
    unsafe extern "C" {
        fn sigpending(set: *mut SigSet) -> std::ffi::c_int;
        fn sigismember(set: *const SigSet, signal: std::ffi::c_int) -> std::ffi::c_int;
        fn nanosleep(wait: *const Timespec, left: *mut Timespec) -> std::ffi::c_int;
    }
    const SIGINT: std::ffi::c_int = 2;
    const SIGTERM: std::ffi::c_int = 15;
    let mut set: SigSet = [0; 16];
    // SAFETY: set has the full libc size and only receives the pending mask.
    let stop = unsafe {
        sigpending(&mut set) == 0
            && (sigismember(&set, SIGINT) == 1 || sigismember(&set, SIGTERM) == 1)
    };
    if stop {
        return false;
    }
    eprintln!(
        "hlthunk_open attempt {attempts} of {OPEN_ATTEMPTS} found no host memory, next in {OPEN_PAUSE_SECS} s"
    );
    let wait = Timespec {
        seconds: OPEN_PAUSE_SECS,
        nanoseconds: 0,
    };
    // SAFETY: wait is a valid LP64 timespec and the remaining time is unused.
    unsafe { nanosleep(&wait, ptr::null_mut()) == 0 }
}

struct Device {
    api: Arc<Api>,
    fd: i32,
    scal: Handle,
    buffers: Vec<Handle>,
    firmware: Box<[u32; 16]>,
    lent: Arc<pinned::Lent>,
    // Device address and handle of each upload buffer, also in `buffers`.
    upload_handles: Vec<(u64, Handle)>,
    // Set while the card may still read an upload buffer.
    uploading: Cell<bool>,
    // Keep H6 verification tied to the scheduler selected at DAG open.
    dag_scheduler: Option<std::path::PathBuf>,
}

impl Device {
    /// Return the close error even when discovery or a checked probe failed.
    fn scoped<T>(images: Images, f: impl FnOnce(&mut Self) -> Result<T>) -> Result<T> {
        let mut dev = Self::open(images)?;
        let result = f(&mut dev);
        dev.finish(result)
    }

    /// Preserve both the original diagnostic and any error releasing SCAL.
    fn finish<T>(mut self, result: Result<T>) -> Result<T> {
        let result = Self::combine(result, self.close());
        after_unload(self, result)
    }

    fn combine<T>(result: Result<T>, closed: Result<()>) -> Result<T> {
        match (result, closed) {
            (result, Ok(())) => result,
            (Ok(_), Err(close)) => Err(close),
            (Err(probe), Err(close)) => {
                Err(format!("{probe}. Device cleanup failed {close}").into())
            }
        }
    }

    fn open(images: Images) -> Result<Self> {
        validate_environment(images)?;
        let api = libraries()?;
        lease()?;
        Self::initialize(api, images)
    }

    // Only open() can admit a real API. Tests exercise the same cleanup
    // path in a child process using local, verified fixture functions.
    fn initialize(api: Api, images: Images) -> Result<Self> {
        #[allow(clippy::arc_with_non_send_sync)]
        let api = Arc::new(api);
        Self::initialize_on(api, images, None)
    }

    // The exchange opener also verifies the network image and module identity.
    fn initialize_on(api: Arc<Api>, images: Images, module: Option<u8>) -> Result<Self> {
        let mut attempts = 0;
        let (fd, restored) = loop {
            attempts += 1;
            // Some failures leave errno untouched. Discard stale state, then
            // snapshot the calling thread's error before any application hook.
            set_errno(0);
            // SAFETY: the caller holds the lease. A group never falls back
            // to the first device if opening a particular module fails.
            let fd = unsafe {
                match module {
                    Some(id) => (api.hlthunk_open_by_module_id)(u32::from(id)),
                    None => (api.hlthunk_open)(scal::HLTHUNK_DEVICE_GAUDI2, ptr::null()),
                }
            };
            let open_error = (fd < 0).then(crate::host::last_os_error);
            // Restore before any pause so a stop reaches the application.
            let restored = scal::restore_signals();
            let Some(error) = open_error else {
                break (fd, restored);
            };
            let code = error.raw_os_error().unwrap_or(0);
            if fd == -1
                && code == ENOMEM
                && attempts < OPEN_ATTEMPTS
                && restored.is_ok()
                && pause_before_reopen(attempts)
            {
                continue;
            }
            let mut message = format!("hlthunk_open failed ({fd})");
            if code > 0 {
                message.push_str(&format!(", last OS error = {error}"));
            }
            if attempts > 1 {
                message.push_str(&format!(", attempts = {attempts}"));
            }
            return Err(message.into());
        };
        // Upload buffers can outlive the device and then unload the libraries
        // from their thread. See pinned::Closing.
        let mut dev = Self {
            api,
            fd,
            scal: ptr::null_mut(),
            buffers: Vec::new(),
            firmware: Box::new(scal::GAUDI2_COMPUTE_CONFIG),
            lent: Arc::default(),
            upload_handles: Vec::new(),
            uploading: Cell::new(false),
            dag_scheduler: None,
        };
        // Take ownership before propagating a failed application callback.
        if let Err(e) = restored {
            return dev.finish(Err(e.into()));
        }
        // SAFETY: the descriptor belongs to this device.
        let model = unsafe { (dev.api.hlthunk_get_device_name_from_fd)(fd) };
        if model != scal::HLTHUNK_DEVICE_GAUDI2 {
            return dev.finish(Err(
                format!("expected Gaudi 2, got device enum {model}").into()
            ));
        }
        let mut handle = ptr::null_mut();
        // SAFETY: fd is live. The fw configuration has the full union size,
        // stable storage through scal_destroy, and the Gaudi 2 sync scheme.
        let rc = unsafe {
            (dev.api.scal_init)(
                fd,
                c":/default.json".as_ptr(),
                &mut handle,
                dev.firmware.as_mut_ptr().cast(),
            )
        };
        let restored = scal::restore_signals();
        if let Err(e) = check("scal_init", rc) {
            return dev.finish(Err(e));
        }
        if handle.is_null() {
            return dev.finish(Err("null SCAL handle".into()));
        }
        dev.scal = handle;
        if let Err(e) = restored {
            return dev.finish(Err(e.into()));
        }
        if let Images::CustomDag(trusted) = images {
            if let Err(e) = trusted.confirm(&dev) {
                return dev.finish(Err(e));
            }
            dev.dag_scheduler = Some(trusted.scheduler_path());
        }
        Ok(dev)
    }

    fn find(
        &self,
        name: &CStr,
        lookup: unsafe extern "C" fn(Handle, *const std::ffi::c_char, *mut Handle) -> i32,
    ) -> Result<Handle> {
        let mut h = ptr::null_mut();
        // SAFETY: private lookups take a live SCAL instance and a terminated name.
        check(&name.to_string_lossy(), unsafe {
            lookup(self.scal, name.as_ptr(), &mut h)
        })?;
        if h.is_null() {
            return Err(format!("null {name:?} handle").into());
        }
        Ok(h)
    }

    fn cluster(&self, name: &CStr, expected: u32) -> Result<ClusterInfo> {
        let handle = self.find(name, self.api.scal_get_cluster_handle_by_name)?;
        let mut info = ClusterInfo::default();
        // SAFETY: the cluster belongs to this instance, with a full LP64 output buffer.
        check("scal_cluster_get_info", unsafe {
            (self.api.scal_cluster_get_info)(handle, &mut info)
        })?;
        eprintln!(
            "{name:?} engines={} completions={}",
            info.num_engines, info.num_completions
        );
        if info.num_engines != expected
            || info.num_completions == 0
            || info.engines[..expected as usize]
                .iter()
                .any(|h| h.is_null())
        {
            return Err("unexpected compute cluster geometry".into());
        }
        Ok(info)
    }

    fn pool_info(&self, name: &CStr) -> Result<(Handle, PoolInfo)> {
        let pool = self.find(name, self.api.scal_get_pool_handle_by_name)?;
        let mut p = PoolInfo::default();
        // SAFETY: pool belongs to this live SCAL instance and p is LP64-sized.
        unsafe {
            check(
                "scal_pool_get_info",
                (self.api.scal_pool_get_info)(pool, &mut p),
            )?;
        }
        if p.scal != self.scal || p.free_size > p.total_size {
            return Err(format!("invalid pool metadata for {name:?}").into());
        }
        Ok((pool, p))
    }

    fn allocate(&mut self, name: &CStr, bytes: u64, align: u64) -> Result<Allocation> {
        if bytes == 0 || !align.is_power_of_two() {
            return Err(
                format!("invalid allocation request {bytes} align {align} in {name:?}").into(),
            );
        }
        let (pool, p) = self.pool_info(name)?;
        if p.free_size < bytes {
            return Err(format!(
                "insufficient pool {name:?}: requested {bytes} bytes, available {} bytes (total {})",
                p.free_size, p.total_size
            )
            .into());
        }
        let mut h = ptr::null_mut();
        let mut info = BufferInfo::default();
        // SAFETY: these calls use one live pool. Track the allocation before
        // any later fallible operation, including buffer discovery.
        unsafe {
            check(
                "scal_allocate_aligned_buffer",
                (self.api.scal_allocate_aligned_buffer)(pool, bytes, align, &mut h),
            )?;
            if h.is_null() {
                return Err("null SCAL allocation".into());
            }
            self.buffers.push(h);
            check(
                "scal_buffer_get_info",
                (self.api.scal_buffer_get_info)(h, &mut info),
            )?;
        }
        // Check the entire allocation against the actual SCAL pool.
        let Some(offset) = info.device_address.checked_sub(p.device_base_address) else {
            return Err("buffer below pool".into());
        };
        if info.pool != pool
            || info.device_address == 0
            || info.device_address & (align - 1) != 0
            || bytes > p.total_size
            || offset > p.total_size - bytes
            || info.device_address.checked_add(bytes).is_none()
        {
            return Err(format!(
                "invalid allocation in {name:?}, offset {offset:#x}, size {bytes}, pool size {}",
                p.total_size
            )
            .into());
        }
        if name == c"host_shared" {
            if info.host_address.is_null()
                || p.host_base_address.is_null()
                || (p.host_base_address as usize).checked_add(offset as usize)
                    != Some(info.host_address as usize)
            {
                return Err("host mapping does not match pool".into());
            }
        } else {
            Arena::hbm(info.device_address, bytes)?;
        }
        if name == c"hbm_shared"
            && (info.core_address == 0
                || p.core_base_address.checked_add(u32::try_from(offset)?)
                    != Some(info.core_address)
                || info.core_address != info.device_address as u32
                || info.core_address.checked_add((bytes - 1) as u32).is_none())
        {
            return Err("invalid HBM shared ARC mapping".into());
        }
        Ok(Allocation {
            handle: h,
            info,
            bytes,
        })
    }
}

impl Drop for Device {
    fn drop(&mut self) {
        if let Err(e) = self.close() {
            eprintln!("device cleanup failed {e}");
        }
    }
}

struct Allocation {
    handle: Handle,
    info: BufferInfo,
    bytes: u64,
}

struct Port {
    stream: Handle,
    cg: Handle,
    ring: Allocation,
    info: StreamInfo,
    state: CompletionGroupInfoV3,
    spin_limit: std::time::Duration,
    // Only while owned by an exchange group. An uncertain group retains
    // every device mapping until process exit instead of freeing it on timeout.
    group_timeout: Option<std::time::Duration>,
}

impl Port {
    fn bind(dev: &mut Device, name: &CStr, group: &CStr, index: u32) -> Result<Self> {
        let stream = dev.find(name, dev.api.scal_get_stream_handle_by_name)?;
        let cg = dev.find(group, dev.api.scal_get_completion_group_handle_by_name)?;
        let mut align = 0;
        // SAFETY: stream was resolved on this live scheduler.
        check("CCB alignment", unsafe {
            (dev.api.scal_stream_get_commands_buffer_alignment)(stream, &mut align)
        })?;
        if !align.is_power_of_two() || u64::from(align) > CCB {
            return Err("unknown CCB alignment".into());
        }
        let ring = dev.allocate(c"host_shared", CCB, CCB)?;
        let mut info = StreamInfo::default();
        let mut state = CompletionGroupInfoV3::default();
        // SAFETY: the host allocation stays bound for the lifetime of this stream.
        unsafe {
            check(
                "bind CCB",
                (dev.api.scal_stream_set_commands_buffer)(stream, ring.handle),
            )?;
            check(
                "stream info",
                (dev.api.scal_stream_get_info)(stream, &mut info),
            )?;
            check(
                "completion info",
                (dev.api.scal_completion_group_get_infoV3)(cg, &mut state),
            )?;
        }
        eprintln!(
            "{name:?} index={} pi={} command={} submission={} cg={} depth={} tdr={} current={} force_order={} credit={}",
            info.index,
            info.current_pi,
            info.command_alignment,
            info.submission_alignment,
            state.index_in_scheduler,
            state.sos_num,
            state.tdr_enabled,
            state.current_value,
            state.force_order,
            state.force_order_inc_value
        );
        if info.index != index
            || info.current_pi != 0
            || info.control_core_buffer != ring.handle
            || info.scheduler_handle.is_null()
            || info.scheduler_handle != state.scheduler_handle
            || info.is_direct_mode != 0
            || state.is_direct_mode != 0
            || state.tdr_enabled > 1
            || !info.command_alignment.is_power_of_two()
            || !info.submission_alignment.is_power_of_two()
            || info.command_alignment > CCB as u32
            || info.submission_alignment > info.command_alignment
            || state.num_slave_schedulers != 0
            || state.sos_num == 0
            || state.index_in_scheduler != index
            || state.force_order > 1
            || state.current_value != 0
        {
            return Err(format!("unsupported stream binding {name:?}").into());
        }
        Ok(Self {
            stream,
            cg,
            ring,
            info,
            state,
            spin_limit: std::time::Duration::ZERO,
            group_timeout: None,
        })
    }
}

/// A session with its private span and caller HBM segments.
type AcquiredDag = (Session, Span, Vec<Span>);

struct Session {
    compute: Port,
    tx: Port,
    rx: Port,
    uploads: submit::Uploads,
    staging: Allocation,
    shared: Allocation,
    hbm: Span,
    hbm_segments: Vec<Span>,
    sram: Span,
    mme: ClusterInfo,
    tpc: ClusterInfo,
    dev: Device,
}

impl Session {
    fn acquire(images: Images) -> Result<Self> {
        let hbm_bytes = match images {
            Images::Mme(_) => 288 << 20,
            Images::MmeV1 => 64 << 20,
            _ => 32 << 20,
        };
        Self::acquire_sized(images, hbm_bytes, 1 << 20)
    }

    fn acquire_hbm(images: Images, hbm_bytes: u64) -> Result<Self> {
        Self::acquire_sized(images, hbm_bytes, 1 << 20)
    }

    fn acquire_sized(images: Images, hbm_bytes: u64, shared_bytes: u64) -> Result<Self> {
        let mut dev = Device::open(images)?;
        // SAFETY: the call returns the available SRAM of this initialized instance.
        let bytes = u64::from(unsafe { (dev.api.scal_get_sram_size)(dev.scal) });
        let sram = Arena::sram(bytes)?.backing();
        let expected = expected_sram_bytes(images);
        if bytes != expected {
            return Err(format!("unexpected SCAL usable SRAM {bytes}, expected {expected}").into());
        }
        let mme = dev.cluster(c"mme", 2)?;
        let tpc = dev.cluster(c"compute_tpc", 24)?;
        let compute = Port::bind(
            &mut dev,
            c"compute1",
            c"compute_completion_queue1",
            COMPUTE_INDEX,
        )?;
        let tx = Port::bind(&mut dev, c"pdma_tx0", c"pdma_tx_completion_queue0", 6)?;
        let rx = Port::bind(&mut dev, c"pdma_rx0", c"pdma_rx_completion_queue0", 3)?;
        let staging = dev.allocate(c"host_shared", STAGING, 4096)?;
        let shared = dev.allocate(c"hbm_shared", shared_bytes, 4096)?;
        let hbm = if matches!(images, Images::Rot | Images::RotQueue(_))
            || matches!(images, Images::Collective(profile) if profile.local())
        {
            rot::isolated_data(&mut dev, hbm_bytes)?
        } else {
            let global = dev.allocate(c"global_hbm", hbm_bytes, 4096)?;
            Arena::hbm(global.info.device_address, global.bytes)?.backing()
        };
        println!(
            "Direct SCAL ready, SRAM {bytes}, HBM {}, shared {}, staging {}, libSynapse absent",
            hbm.bytes(),
            shared.bytes,
            staging.bytes
        );
        Ok(Self {
            compute,
            tx,
            rx,
            uploads: submit::Uploads::default(),
            staging,
            shared,
            hbm,
            hbm_segments: vec![hbm],
            sram,
            mme,
            tpc,
            dev,
        })
    }

    // As in packets::core_span, ARC recipe addresses must stay in one
    // region. DAG shared storage uses HBM1 (region 5), including setup
    // pages and kernel windows. Device::allocate checked the low-word alias.
    fn dag_shared_mapping(start: u32, bytes: u64) -> bool {
        start >> 28 == 5 && bytes != 0 && bytes <= 0x6000_0000 - u64::from(start)
    }

    /// Like [Self::acquire_dag_on] for the first of several validated requests
    /// that fits. Opens the device once and reads both free sizes before any
    /// session allocation, including stream rings and staging.
    fn acquire_dag_choosing(
        images: Images,
        requests: &[dag::Request],
    ) -> Result<(AcquiredDag, usize, dag::PoolFree)> {
        let dev = Device::open(images)?;
        let free = dag::PoolFree {
            global_hbm: dev.pool_info(c"global_hbm")?.1.free_size,
            hbm_shared: dev.pool_info(c"hbm_shared")?.1.free_size,
        };
        let index = dag::first_fit(requests, free)?;
        let acquired = Self::acquire_dag_on(dev, images, &requests[index], None)?;
        Ok((acquired, index, free))
    }

    /// Allocate a checked [`dag::Request`] on a freshly opened device: the
    /// commands and setup pages, the private storage by itself and one or more
    /// caller HBM data segments.
    ///
    /// Without a segment plan, tries a single contiguous caller HBM allocation
    /// first and falls back to checked 4 KiB-aligned segments if `global_hbm`
    /// is fragmented. With `plans`, the largest that fits the free pool
    /// replaces the requested shared bytes.
    fn acquire_dag_on(
        mut dev: Device,
        images: Images,
        request: &dag::Request,
        plans: Option<&[dag::StockCommandPlan]>,
    ) -> Result<(Self, Span, Vec<Span>)> {
        const PAGE: u64 = 4096;
        let (private_bytes, hbm_bytes) = (request.private_bytes, request.hbm_bytes);
        let total_needed = private_bytes + hbm_bytes;
        // SAFETY: the call returns the available SRAM of this initialized instance.
        let bytes = u64::from(unsafe { (dev.api.scal_get_sram_size)(dev.scal) });
        let sram = Arena::sram(bytes)?.backing();
        let expected = expected_sram_bytes(images);
        if bytes != expected {
            return Err(format!("unexpected SCAL usable SRAM {bytes}, expected {expected}").into());
        }
        let mme = dev.cluster(c"mme", 2)?;
        let tpc = dev.cluster(c"compute_tpc", 24)?;
        let compute = Port::bind(
            &mut dev,
            c"compute1",
            c"compute_completion_queue1",
            COMPUTE_INDEX,
        )?;
        let tx = Port::bind(&mut dev, c"pdma_tx0", c"pdma_tx_completion_queue0", 6)?;
        let rx = Port::bind(&mut dev, c"pdma_rx0", c"pdma_rx_completion_queue0", 3)?;
        let staging = dev.allocate(c"host_shared", STAGING, PAGE)?;
        let shared_bytes = match plans {
            None => request.need.hbm_shared,
            Some(plans) => {
                let (_, pool) = dev.pool_info(c"hbm_shared")?;
                dag::StockCommandPlan::select(plans, pool.free_size)?.allocation_bytes()
            }
        };
        let shared = dev.allocate(c"hbm_shared", shared_bytes, PAGE)?;
        if !Self::dag_shared_mapping(shared.info.core_address, shared.bytes) {
            return Err("DAG shared allocation exceeds ARC HBM1".into());
        }
        let shared_span = Arena::hbm(shared.info.device_address, shared.bytes)?.backing();

        let (_, pool) = dev.pool_info(c"global_hbm")?;
        if pool.free_size < total_needed {
            return Err(format!(
                "insufficient global_hbm free memory: requested {total_needed} bytes ({hbm_bytes} user + {private_bytes} private), available {} bytes (total {})",
                pool.free_size, pool.total_size
            )
            .into());
        }

        // Reserve private session storage in its own dedicated SCAL buffer so it is
        // structurally separate from all caller data segments.
        let private_alloc =
            dev.allocate(c"global_hbm", private_bytes, request.private_align())?;
        let private_span =
            Arena::hbm(private_alloc.info.device_address, private_alloc.bytes)?.backing();

        let mut user_segments = Vec::new();
        if let Some(sizes) = &request.segments {
            for &seg_bytes in sizes {
                let alloc = dev.allocate(c"global_hbm", seg_bytes, PAGE)?;
                user_segments.push(Arena::hbm(alloc.info.device_address, alloc.bytes)?.backing());
            }
        } else {
            match dev.allocate(c"global_hbm", hbm_bytes, PAGE) {
                Ok(alloc) => {
                    user_segments
                        .push(Arena::hbm(alloc.info.device_address, alloc.bytes)?.backing());
                }
                Err(first_err) => {
                    let (_, after) = dev.pool_info(c"global_hbm")?;
                    if after.free_size < hbm_bytes {
                        return Err(first_err);
                    }
                    // Fragmented global_hbm fallback: carve 4 KiB-aligned segments
                    // greedily down to MIN_HBM_BYTES.
                    let mut remaining = hbm_bytes;
                    let mut chunk = (hbm_bytes / 2) & !(PAGE - 1);
                    while remaining > 0 {
                        let try_bytes = remaining.min(chunk.max(dag::MIN_HBM_BYTES));
                        match dev.allocate(c"global_hbm", try_bytes, PAGE) {
                            Ok(alloc) => {
                                user_segments.push(
                                    Arena::hbm(alloc.info.device_address, alloc.bytes)?.backing(),
                                );
                                remaining -= try_bytes;
                            }
                            Err(_) => {
                                if try_bytes <= dag::MIN_HBM_BYTES {
                                    return Err(format!(
                                        "fragmented global_hbm could not satisfy {hbm_bytes} bytes ({remaining} bytes short; initial error: {first_err})"
                                    )
                                    .into());
                                }
                                chunk = ((try_bytes / 2) & !(PAGE - 1)).max(dag::MIN_HBM_BYTES);
                            }
                        }
                    }
                }
            }
        }

        let mut all_regions = Vec::with_capacity(user_segments.len() + 3);
        all_regions.push(shared_span);
        all_regions.push(sram);
        all_regions.push(private_span);
        all_regions.extend_from_slice(&user_segments);
        if !Span::disjoint(&all_regions) {
            return Err("overlapping live SCAL HBM segments or reservations".into());
        }

        let mut hbm_segments = Vec::with_capacity(user_segments.len() + 1);
        hbm_segments.push(private_span);
        hbm_segments.extend_from_slice(&user_segments);

        println!(
            "Direct SCAL ready, SRAM {bytes}, HBM {hbm_bytes} ({} segment(s)) + private {private_bytes}, shared {}, staging {}, libSynapse absent",
            user_segments.len(),
            shared.bytes,
            staging.bytes
        );
        Ok((
            Self {
                compute,
                tx,
                rx,
                uploads: submit::Uploads::default(),
                staging,
                shared,
                hbm: private_span,
                hbm_segments,
                sram,
                mme,
                tpc,
                dev,
            },
            private_span,
            user_segments,
        ))
    }

    fn tpc_engine_ids(&self) -> Result<[u32; 24]> {
        let mut ids = [0; 24];
        for (id, &handle) in ids.iter_mut().zip(&self.tpc.engines) {
            let mut core = scal::CoreInfo::default();
            // SAFETY: cluster discovery checked all 24 engine handles.
            check("compute TPC core", unsafe {
                (self.dev.api.scal_control_core_get_info)(handle, &mut core)
            })?;
            if core.scal != self.dev.scal {
                return Err("foreign TPC core".into());
            }
            *id = core.idx;
        }
        Ok(ids)
    }

    fn install_h6(
        &mut self,
        table: Span,
        readback: Span,
        data: &crate::tpc::Coefficients<'_>,
        clear_sob: bool,
    ) -> Result<crate::packets::h6::VerifiedH6> {
        use crate::packets::h6::{H6Plan, READBACK_BYTES};
        const SCHED_SHA256: [u8; 32] = [
            0xab, 0xad, 0x56, 0x2f, 0x2a, 0x0a, 0xb9, 0xe8, 0xbd, 0x91, 0x31, 0x0d, 0xd6, 0x8a,
            0xe0, 0x79, 0x9e, 0xf1, 0xbe, 0x18, 0x19, 0x44, 0x49, 0x17, 0x49, 0x14, 0xce, 0x41,
            0x71, 0x7a, 0x25, 0xd3,
        ];
        if readback.bytes() != READBACK_BYTES {
            return Err("invalid H6 readback span".into());
        }
        let path = self
            .dev
            .dag_scheduler
            .as_deref()
            .unwrap_or_else(|| Path::new("/opt/habanalabs/engines_fw/sched_cmpt_media.bin"));
        let scheduler = fs::read(path)?;
        if g2cf_proto::crypto::sha256(&scheduler) != SCHED_SHA256 {
            return Err("unaudited compute scheduler".into());
        }
        let ids = self.tpc_engine_ids()?;
        let plan = H6Plan::new(table, ids)?;
        let mut ccb = self.compute.builder()?;
        plan.emit(&mut ccb, readback.address() as u32)?;
        if self.compute.completion().force_order_inc != 1 || self.compute.state.sos_num <= 1 {
            return Err("unsupported compute barrier".into());
        }
        self.upload(table, data.bytes())?;
        if self.download(table)? != data.bytes() {
            return Err("H6 upload mismatch".into());
        }
        self.upload(readback, &[0xa5; READBACK_BYTES as usize])?;
        self.drain_tpc_setup(ccb, clear_sob)?;
        Ok(plan.verify(&self.download(readback)?)?)
    }
}

/// Discover real allocations, streams and completions. This opens the card.
pub fn probe() -> Result<()> {
    with_session(|session| session.inspect_sync())
}

fn with_session<T>(run: impl FnOnce(&mut Session) -> Result<T>) -> Result<T> {
    with_images(Images::Stock, run)
}

fn with_hbm_session<T>(hbm_bytes: u64, run: impl FnOnce(&mut Session) -> Result<T>) -> Result<T> {
    let mut session = Session::acquire_hbm(Images::Stock, hbm_bytes)?;
    let result = run(&mut session);
    session.dev.finish(result)
}

fn with_images<T>(images: Images, run: impl FnOnce(&mut Session) -> Result<T>) -> Result<T> {
    let mut session = Session::acquire(images)?;
    let result = run(&mut session);
    session.dev.finish(result)
}

/// Exercise static QMAN notifications and the optional cross-engine fence.
pub fn signals(fenced: bool) -> Result<()> {
    with_session(|s| s.signal_test(fenced))
}

/// Check the HBM mapping and the full usable SRAM range with guarded PDMA.
pub fn roundtrip() -> Result<()> {
    with_session(Session::transfers)
}

/// Run the first BF16 canary, or the complete BF16 and FP8 test matrix.
pub fn gemms(smoke: bool) -> Result<()> {
    with_session(|s| s.gemms(smoke))
}

/// Sweep checked BF16 geometries and memory placements on both engines.
pub fn geometry() -> Result<()> {
    with_session(Session::geometry)
}

/// Authenticate the original BF16 add or a pinned native unroll width
/// before acquiring a stock context.
/// Accept its pinned raw text or the matching relocation-free ELF section.
pub fn chain(path: &Path) -> Result<()> {
    with_add(path, true, |s, k| s.chain(k))
}

fn with_add(
    path: &Path,
    allow_unroll: bool,
    run: impl FnOnce(&mut Session, &crate::tpc::Authenticated<'_>) -> Result<()>,
) -> Result<()> {
    use crate::{kernel::Kernel, tpc::BF16_ADD};
    let data = fs::read(path)?;
    let kernel = if data.starts_with(b"\x7fELF") {
        Kernel::elf(&data, ".text")?
    } else {
        Kernel::binary(&data)?
    };
    let add = if allow_unroll && g2cf_proto::crypto::sha384(kernel.text()) != BF16_ADD.text_sha384 {
        crate::tpc::native::Pointwise::Bf16Add
            .identify(kernel.text())?
            .authenticate(kernel)?
    } else {
        BF16_ADD.authenticate(kernel)?
    };
    with_session(|s| run(s, &add))
}

fn copy_fixture(text: &[u8], dynamic: bool) -> Result<Vec<u8>> {
    // Preserve the original fixed fixture and its independent pin.
    if let Ok(image) = crate::tpc::kernel_image(text) {
        return Ok(image);
    }
    let plan = crate::tpc::native::Pointwise::Bf16Copy.identify(text)?;
    // Dynamic firmware accepts any per-rank row count. The stock
    // overlap context uses the same fixed row count on all 24 ranks.
    let context = crate::tpc::copy_context();
    let group = u32::from(plan.unroll);
    if (dynamic && group != 1)
        || !context[6].is_multiple_of(group)
        || !context[11].is_multiple_of(group)
    {
        return Err("unsupported TPC copy group width".into());
    }
    Ok(plan
        .authenticate(crate::kernel::Kernel::binary(text)?)?
        .image())
}

/// Compare resident BF16 GEMM and broadcast TPC copy submissions.
pub fn overlap(path: &Path) -> Result<()> {
    let kernel = copy_fixture(&fs::read(path)?, false)?;
    with_session(|s| s.overlap(&kernel))
}

/// Load only the pinned TPC engine override, with a separate boot check.
pub fn tpc_engine(path: Option<&Path>) -> Result<()> {
    let kernel = match path {
        Some(path) => copy_fixture(&fs::read(path)?, true)?,
        None => Vec::new(),
    };
    with_images(Images::Tpc, |s| s.tpc_live(&kernel, path.is_none()))
}

/// Check the entire isolated TPC loader configuration offline.
pub fn tpc_preflight() -> Result<()> {
    validate_environment(Images::Tpc)?;
    check_libraries()
}

/// Check the pinned compute eDMA override offline.
pub fn edma_preflight() -> Result<()> {
    validate_environment(Images::Edma)?;
    check_libraries()
}

/// Test eDMA boot alone or the two-bank HBM to SRAM round trip.
pub fn edma_engine(boot_only: bool) -> Result<()> {
    with_images(Images::Edma, |s| s.edma_live(boot_only))
}

/// Validate the isolated compute scheduler image and config without a card.
pub fn scheduler_preflight() -> Result<()> {
    validate_environment(Images::Scheduler)?;
    check_libraries()
}

/// Verify ARCFARM_0 boot or run the autonomous conditional commands.
pub fn scheduler(boot_only: bool) -> Result<()> {
    let mut dev = Device::open(Images::Scheduler)?;
    let result = sched::run(&mut dev, boot_only);
    dev.finish(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_listed_builds_and_a_thunk_the_caller_names_are_accepted() {
        let own = "0123456789abcdef".repeat(4);
        let other = "f".repeat(64);
        let caller = [own.clone()];
        let good = || (THUNK_VERSION.to_owned(), Ok(()));
        let unasked = || panic!("a listed build and libscal.so are not asked");

        let [(scal, scal_builds), (thunk, thunk_builds)] = LIBRARIES;
        assert_eq!((scal, thunk), ("libscal.so", THUNK));
        for (name, listed) in LIBRARIES {
            for digest in listed {
                assert!(is_sha256(digest));
                assert_eq!(refuse_build(name, Some(digest), listed, &[], unasked), None);
            }
        }
        // A digest that the caller names is no build of the other library.
        for digest in [&own[..], thunk_builds[0]] {
            let why = refuse_build(scal, Some(digest), scal_builds, &caller, unasked).unwrap();
            assert!(why.starts_with("unverified libscal.so build") && why.ends_with(digest));
        }
        let thunk = |digest, caller: &[String], says: fn() -> _| {
            refuse_build(THUNK, digest, thunk_builds, caller, says)
        };
        assert_eq!(thunk(Some(&own), &caller, good), None);
        // Unknown to both, no caller, no digest at all, SCAL's digest.
        for (digest, caller) in [
            (Some(&other[..]), &caller[..]),
            (Some(&own), &[]),
            (None, &caller),
            (Some(scal_builds[0]), &caller),
        ] {
            let why = thunk(digest, caller, good).unwrap();
            for part in [
                "unverified libhl-thunk.so build",
                digest.unwrap_or("SHA-256 unavailable"),
                "not accepted by the caller",
                "version text \"1.24.2-\"",
                "all functions exported",
            ] {
                assert!(why.contains(part), "{part}: {why}");
            }
        }
        // The caller's word does not replace the version or a function.
        let version = thunk(Some(&own), &caller, || ("1.24.3-".into(), Ok(()))).unwrap();
        assert!(version.contains(", accepted by the caller, version text \"1.24.3-\""));
        let missing = || (THUNK_VERSION.to_owned(), Err("hlthunk_x".to_owned()));
        let missing = thunk(Some(&own), &caller, missing).unwrap();
        assert!(missing.ends_with("missing function hlthunk_x"), "{missing}");
    }

    #[test]
    fn a_caller_names_a_build_by_a_complete_lowercase_digest() {
        let good = "0123456789abcdef".repeat(4);
        assert!(is_sha256(&good));
        let shouted = good.to_uppercase();
        let named = format!("{good}  file");
        for bad in ["", "7c58", &good[1..], &shouted, &named] {
            assert!(accept_thunk_builds(&[&good, bad]).is_err(), "{bad:?}");
        }
        // A refused call sets nothing.
        assert!(CALLER_THUNKS.get().is_none());
    }

    #[test]
    fn the_stock_override_is_what_the_preflight_compares_with() {
        for (wide, bytes) in [(false, STOCK_SRAM_CONFIG), (true, STOCK_SRAM_WIDE_CONFIG)] {
            let given = stock_sram_override(wide);
            assert_eq!(given, bytes);
            let expected = select_override(Images::StockSram, Some(given), STOCK_SRAM_CONFIG);
            assert!(check_stock_override(false, false, Some(given), expected, "x").is_ok());
        }
    }

    #[test]
    fn dag_shared_region_includes_private_setup() {
        let len = dag::MAX_STOCK_SHARED_BYTES + 8192;
        let start = 0x6000_0000 - len as u32;
        for base in [0x5000_0000, 0x5200_0000, start] {
            assert!(Session::dag_shared_mapping(base, len));
        }
        // The wide pool follows the 32 MiB binary pool and ends the region.
        let wide = dag::MAX_STOCK_WIDE_SHARED_BYTES + 8192;
        assert_eq!(wide, (256 - 32) << 20);
        assert!(Session::dag_shared_mapping(0x5200_0000, wide));
        assert!(!Session::dag_shared_mapping(0x5200_0000, wide + 4096));
        assert!(!Session::dag_shared_mapping(0x5200_1000, wide));
        for base in [
            0x4fff_f000,
            start + 4096,
            0x6000_0000,
            0x9000_0000,
            u32::MAX,
        ] {
            assert!(!Session::dag_shared_mapping(base, len));
        }
        for bytes in [0, len + 1, u64::MAX] {
            assert!(!Session::dag_shared_mapping(start, bytes));
        }
    }

    #[test]
    fn close_preserves_the_primary_failure() {
        assert_eq!(Device::combine(Ok(7), Ok(())).unwrap(), 7);
        for (a, b, parts) in [
            (Err("trial".into()), Ok(()), &["trial"][..]),
            (Ok(()), Err("close".into()), &["close"][..]),
            (
                Err("trial".into()),
                Err("close".into()),
                &["trial", "close"][..],
            ),
        ] {
            let e = Device::combine(a, b).unwrap_err().to_string();
            assert!(parts.iter().all(|s| e.contains(s)));
        }
    }

    #[test]
    fn exact_queue_authority() {
        assert!(holder_matches("owner=dev/x\nnote=dry\n", "dev/x"));
        for s in [
            "",
            "owner=dev/xx",
            "note=owner=dev/x",
            "owner=dev/x\nowner=dev/y",
        ] {
            assert!(!holder_matches(s, "dev/x"));
        }
        assert!(!holder_matches("owner=", ""));
    }

    #[test]
    fn stock_sram_config_preserves_barrier_placement_and_private_sync() {
        let full = std::str::from_utf8(CONFIG).unwrap();
        let stock = std::str::from_utf8(STOCK_SRAM_CONFIG).unwrap();
        let full_ops: Vec<_> = full
            .lines()
            .map(|l| l.trim().trim_end_matches(','))
            .filter(|l| l.starts_with('{'))
            .collect();
        let stock_ops: Vec<_> = stock
            .lines()
            .map(|l| l.trim().trim_end_matches(','))
            .filter(|l| l.starts_with('{'))
            .collect();
        assert_eq!(full_ops.len(), stock_ops.len() + 1);
        assert_eq!(&full_ops[..stock_ops.len()], stock_ops.as_slice());
        assert_eq!(
            full_ops[stock_ops.len()],
            r#"{"op":"replace","path":"/gaudi2/memory/tpc_barrier_in_sram","value":false}"#
        );
        assert!(stock_ops.contains(
            &r#"{"op":"test","path":"/gaudi2/memory/tpc_barrier_in_sram","value":true}"#
        ));
        assert!(stock_ops.contains(
            &r#"{"op":"add","path":"/gaudi2/sync/sync_managers/2/sos_pools/-","value":{"base_index":512,"name":"g2cf_sos","size":8}}"#
        ));
        assert!(stock_ops.contains(
            &r#"{"op":"add","path":"/gaudi2/sync/sync_managers/2/monitors_pools/-","value":{"base_index":640,"name":"g2cf_monitors","size":24}}"#
        ));
        // Last entry before ']' must not carry a trailing comma.
        let non_empty: Vec<_> = stock
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .collect();
        assert_eq!(non_empty.first(), Some(&"["));
        assert_eq!(non_empty.last(), Some(&"]"));
        assert!(!non_empty[non_empty.len() - 2].ends_with(','));

        assert_eq!(expected_sram_bytes(Images::Stock), SRAM_BYTES);
        assert_eq!(
            expected_sram_bytes(Images::StockSram),
            SRAM_BYTES - crate::arena::SCAL_BARRIER_BYTES
        );
    }

    #[test]
    fn wide_overrides_only_enlarge_the_shared_pool() {
        const POOLS: &str = "/gaudi2/memory/control_cores_memory_pools";
        for (base, wide) in [
            (CONFIG, WIDE_CONFIG),
            (STOCK_SRAM_CONFIG, STOCK_SRAM_WIDE_CONFIG),
            (include_bytes!("../mme-sram.json"), MME_SRAM_WIDE_CONFIG),
        ] {
            let base = std::str::from_utf8(base).unwrap().trim_end();
            let wide = std::str::from_utf8(wide).unwrap();
            let added = wide
                .strip_prefix(base.strip_suffix("\n]").unwrap())
                .unwrap();
            let ops: Vec<_> = added.lines().map(str::trim).collect();
            // Every pool is compared first, so a changed layout fails closed.
            assert_eq!(ops.len(), 4);
            assert_eq!(ops[0], ",");
            assert!(ops[1].starts_with(&format!(r#"{{"op":"test","path":"{POOLS}","value":["#)));
            assert!(ops[1].contains(r#"{"name":"hbm_shared","region_base":5,"size":128,"type":"HBM"},{"name":"hbm_binary","region_base":0,"size":32,"type":"HBM"}]"#));
            assert_eq!(
                ops[2],
                format!(r#"{{"op":"replace","path":"{POOLS}/2/size","value":224}}"#)
            );
            assert_eq!(ops[3], "]");
        }
    }

    #[test]
    fn large_arenas_need_the_matching_wide_override() {
        const MME_SRAM: &[u8] = include_bytes!("../mme-sram.json");
        let stock = (
            dag::MAX_STOCK_SHARED_BYTES,
            dag::MAX_STOCK_WIDE_SHARED_BYTES,
        );
        let compact = (
            dag::MAX_COMPACT_SHARED_BYTES,
            dag::MAX_COMPACT_WIDE_SHARED_BYTES,
        );
        let configs = [
            CONFIG,
            WIDE_CONFIG,
            STOCK_SRAM_CONFIG,
            STOCK_SRAM_WIDE_CONFIG,
            MME_SRAM,
            MME_SRAM_WIDE_CONFIG,
        ];
        for (images, (limit, most), base, wide) in [
            (Images::Stock, stock, CONFIG, WIDE_CONFIG),
            (
                Images::StockSram,
                stock,
                STOCK_SRAM_CONFIG,
                STOCK_SRAM_WIDE_CONFIG,
            ),
            (Images::DagCompactMme, compact, MME_SRAM, MME_SRAM_WIDE_CONFIG),
            (
                Images::DagCompactReports,
                compact,
                MME_SRAM,
                MME_SRAM_WIDE_CONFIG,
            ),
            (
                Images::DagCompactSramB,
                compact,
                MME_SRAM,
                MME_SRAM_WIDE_CONFIG,
            ),
        ] {
            assert_eq!(images.storage().shared_limit(false), limit);
            if let Some(image) = images.dag_mme() {
                assert_eq!(dag_override(image, false), base);
                assert_eq!(dag_override(image, true), wide);
            }
            for cfg in std::iter::once(None).chain(configs.map(Some)) {
                let selected = cfg == Some(wide);
                assert_eq!(
                    select_override(images, cfg, base),
                    if selected { wide } else { base }
                );
                check_fixed_arena(images, limit, cfg).unwrap();
                for bytes in [limit + 4096, most] {
                    let allowed = check_fixed_arena(images, bytes, cfg).is_ok();
                    assert_eq!(allowed, selected);
                }
            }
        }
        for images in [
            Images::Mme(MmeLayout::Compact),
            Images::MmeV1,
            Images::Rot,
            Images::Scheduler,
        ] {
            assert!(wide_override(images).is_none());
            for cfg in configs {
                assert!(check_fixed_arena(images, stock.0 + 4096, Some(cfg)).is_err());
            }
        }
    }

    #[test]
    fn stock_override_admission_fails_closed() {
        assert!(check_stock_override(false, false, Some(CONFIG), CONFIG, "full-sram.json").is_ok());
        assert!(
            check_stock_override(
                false,
                false,
                Some(STOCK_SRAM_CONFIG),
                STOCK_SRAM_CONFIG,
                "stock-sram.json",
            )
            .is_ok()
        );
        // Crossed overrides, missing override, or custom firmware paths must fail closed.
        assert!(
            check_stock_override(
                false,
                false,
                Some(CONFIG),
                STOCK_SRAM_CONFIG,
                "stock-sram.json",
            )
            .is_err()
        );
        assert!(
            check_stock_override(
                false,
                false,
                Some(STOCK_SRAM_CONFIG),
                CONFIG,
                "full-sram.json",
            )
            .is_err()
        );
        assert!(
            check_stock_override(false, false, None, STOCK_SRAM_CONFIG, "stock-sram.json").is_err()
        );
        assert!(
            check_stock_override(
                true,
                false,
                Some(STOCK_SRAM_CONFIG),
                STOCK_SRAM_CONFIG,
                "stock-sram.json",
            )
            .is_err()
        );
        assert!(
            check_stock_override(
                false,
                true,
                Some(STOCK_SRAM_CONFIG),
                STOCK_SRAM_CONFIG,
                "stock-sram.json",
            )
            .is_err()
        );
    }
}
