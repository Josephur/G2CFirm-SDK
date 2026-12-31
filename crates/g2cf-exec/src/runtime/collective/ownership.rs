// SPDX-License-Identifier: MIT OR Apache-2.0
//! Multi-card NIC ARC, network eDMA, and SM2 pool ownership enforcement.
//!
//! Enforces the single-owner rule before any accelerator device is opened:
//! - **One owner per card and process:** `"exchange"` or `"helper"`, never both.
//! - **Multi-card / exchange sessions (`cards >= 2` or `exchanges_enabled`):**
//!   All 24 NIC ports and all 24 NIC ARCs (`nic_scaleup` + `nic_scaleout`),
//!   `network_edma_0` (`DCORE2_EDMA_1`, `DCORE3_EDMA_0`, `DCORE3_EDMA_1`), and
//!   all five collective schedulers (`schedulers/1..=5`) belong to the exchange
//!   domain. Helper roles on NIC ARCs and local-copy roles on `network_edma_0`
//!   are refused with a plain-language conflict error, and the SCAL override
//!   must select `eng_g2cf_nic_scale_up` on `nic_scaleup` while keeping
//!   `nic_scaleout`, `network_edma_0`, and `schedulers/1..=5` stock.
//! - **Single-card sessions (`cards == 1 && !exchanges_enabled`):**
//!   Helper roles on NIC ARCs and local `network_edma_0` copy roles stay
//!   completely unchanged.

use crate::firmware::{Overrides, Plan, Role, Source};
use g2cf_proto::network::sm2::{
    COMPUTE_MON_BASE, COMPUTE_MON_COUNT, COMPUTE_MON_POOL_NAME, COMPUTE_SOB_BASE,
    COMPUTE_SOB_COUNT, COMPUTE_SOB_POOL_NAME, EXTERNAL_SINGLE_CARD_SOBS, LEGACY_WTD_MON_BASE,
    LEGACY_WTD_MON_COUNT, LEGACY_WTD_SOB_BASE, LEGACY_WTD_SOB_COUNT, NET_MON_BASE, NET_MON_COUNT,
    NET_MON_POOL_NAME, NET_SOB_BASE, NET_SOB_COUNT, NET_SOB_POOL_NAME, STOCK_SM2_MON_END,
    STOCK_SM2_SOB_END,
};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

/// Unified SCAL RFC 6902 override: stock compute + `eng_g2cf_nic_scale_up` + full SRAM,
/// with disjoint `g2cf_sos` (`512+8`), `g2cf_monitors` (`640+24`), `g2cf_net_sos` (`768+64`),
/// and `g2cf_net_monitors` (`768+48`).
pub const COMPUTE_NET_CONFIG: &[u8] = include_bytes!("../../../compute-net.json");
/// Like [`COMPUTE_NET_CONFIG`], raising `hbm_shared` in `ARC_REGION5_HBM1` from 128 MiB to 224 MiB.
pub const COMPUTE_NET_WIDE_CONFIG: &[u8] = include_bytes!("../../../compute-net-wide.json");
/// Unified SCAL RFC 6902 override: G2CFirm MME (`eng_g2cf_mme`) + stock compute scheduler/TPC/eDMA,
/// with `eng_g2cf_nic_scale_up`, full SRAM, and disjoint compute & network SM2 pools.
pub const MME_SRAM_NET_CONFIG: &[u8] = include_bytes!("../../../mme-sram-net.json");
/// Like [`MME_SRAM_NET_CONFIG`], raising `hbm_shared` in `ARC_REGION5_HBM1` from 128 MiB to 224 MiB.
pub const MME_SRAM_NET_WIDE_CONFIG: &[u8] = include_bytes!("../../../mme-sram-net-wide.json");
/// Unified SCAL RFC 6902 override: G2CFirm compute (`sched_g2cf_cmpt`, `eng_g2cf_tpc`,
/// `eng_g2cf_mme`, `eng_g2cf_edma`), with `eng_g2cf_nic_scale_up`, full SRAM, and disjoint pools.
pub const COMBINED_NET_CONFIG: &[u8] = include_bytes!("../../../combined-net.json");

/// Expected SCAL binary stem for the multi-card exchange NIC image.
pub const EXCHANGE_NIC_BINARY_STEM: &str = "eng_g2cf_nic_scale_up";
/// Expected SCAL binary filename for the multi-card exchange NIC image.
pub const EXCHANGE_NIC_FILENAME: &str = "eng_g2cf_nic_scale_up.bin";

/// Exclusive owner of the card's NIC ARCs for one process/session.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NicOwnerRole {
    /// Multi-card exchange transport owns all 24 NIC ports/ARCs and reserves
    /// `network_edma_0` + collective schedulers `1..=5` as stock/idle.
    Exchange,
    /// Single-card helper role on NIC ARCs (row readers, watchdogs, samplers).
    Helper,
}

/// Requested session configuration checked **before** opening any card.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SessionPolicy {
    /// Number of cards in this session (`1` = single-card, `>= 2` = multi-card).
    pub card_count: usize,
    /// Whether inter-card exchanges are enabled in this session.
    pub exchanges_enabled: bool,
    /// Whether the caller requests any helper role on NIC ARCs.
    pub helper_nic_requested: bool,
    /// Whether the caller requests local-copy ownership of `network_edma_0`.
    pub network_edma_local_copy_requested: bool,
    /// Whether the SCAL override must declare the unified disjoint pools
    /// (`g2cf_sos` `512+8`, `g2cf_monitors` `640+24`, `g2cf_net_sos` `768+64`,
    /// `g2cf_net_monitors` `768+48`). `false` permits legacy standalone `nic-wtd.json`.
    pub require_unified_net_pools: bool,
}

impl SessionPolicy {
    /// Standard multi-card exchange session (`cards >= 2`, exchanges on, no helpers).
    pub const fn multi_card_exchange(card_count: usize, require_unified_net_pools: bool) -> Self {
        Self {
            card_count,
            exchanges_enabled: true,
            helper_nic_requested: false,
            network_edma_local_copy_requested: false,
            require_unified_net_pools,
        }
    }

    /// Standard single-card helper session (`cards == 1`, no exchanges).
    pub const fn single_card_helper(network_edma_local_copy: bool) -> Self {
        Self {
            card_count: 1,
            exchanges_enabled: false,
            helper_nic_requested: true,
            network_edma_local_copy_requested: network_edma_local_copy,
            require_unified_net_pools: false,
        }
    }

    /// True whenever this session claims exclusive exchange ownership of NIC ARCs.
    pub const fn claims_exchange_domain(self) -> bool {
        self.card_count >= 2 || self.exchanges_enabled
    }

    /// Resolved NIC owner role when valid.
    pub const fn owner_role(self) -> Option<NicOwnerRole> {
        if self.claims_exchange_domain() {
            if self.helper_nic_requested {
                None
            } else {
                Some(NicOwnerRole::Exchange)
            }
        } else if self.helper_nic_requested {
            Some(NicOwnerRole::Helper)
        } else {
            None
        }
    }
}

/// Plain-language ownership or SCAL-override conflict detected before opening any card.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum OwnershipConflict {
    InvalidCardCount(usize),
    HelperNicConflict {
        card_count: usize,
        exchanges_enabled: bool,
    },
    NetworkEdmaConflict {
        card_count: usize,
        exchanges_enabled: bool,
    },
    InvalidOverrideJson(String),
    MissingExchangeNicOverride {
        found: Option<String>,
    },
    ConflictingNicScaleUpImage {
        found: String,
    },
    ConflictingNicScaleOutOverride {
        path: String,
        value: String,
    },
    ConflictingNetworkEdmaOrSchedulerOverride {
        path: String,
        value: String,
    },
    DisallowedOverrideOperation {
        op: String,
        path: String,
        reason: String,
    },
    InvalidUnifiedSm2Pools(String),
}

impl fmt::Display for OwnershipConflict {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidCardCount(n) => {
                write!(f, "invalid session card count {n} (expected 1..=8)")
            }
            Self::HelperNicConflict {
                card_count,
                exchanges_enabled,
            } => write!(
                f,
                "NIC ARC ownership conflict: helper roles on NIC ARCs cannot be combined with \
                 multi-card or exchange sessions (card_count={card_count}, exchanges_enabled={exchanges_enabled}); \
                 all 24 NIC ports and ARCs belong exclusively to the exchange transport"
            ),
            Self::NetworkEdmaConflict {
                card_count,
                exchanges_enabled,
            } => write!(
                f,
                "network eDMA ownership conflict: local-copy helper roles on network_edma_0 are refused \
                 during multi-card or exchange sessions (card_count={card_count}, exchanges_enabled={exchanges_enabled}); \
                 network_edma_0 and collective schedulers 1..=5 stay stock and idle"
            ),
            Self::InvalidOverrideJson(msg) => {
                write!(f, "invalid SCAL RFC 6902 override JSON: {msg}")
            }
            Self::MissingExchangeNicOverride { found } => write!(
                f,
                "multi-card exchange session requires SCAL override replacing nic_scaleup with \
                 \"{EXCHANGE_NIC_BINARY_STEM}\" (found {found:?})"
            ),
            Self::ConflictingNicScaleUpImage { found } => write!(
                f,
                "NIC ARC ownership conflict: SCAL override replaces nic_scaleup with \"{found}\" \
                 instead of exchange image \"{EXCHANGE_NIC_BINARY_STEM}\""
            ),
            Self::ConflictingNicScaleOutOverride { path, value } => write!(
                f,
                "NIC ARC ownership conflict: SCAL override modifies nic_scaleout ({path} -> {value}) \
                 while all 24 NIC ARCs belong exclusively to the exchange transport"
            ),
            Self::ConflictingNetworkEdmaOrSchedulerOverride { path, value } => write!(
                f,
                "network eDMA/scheduler ownership conflict: SCAL override modifies {path} -> {value} \
                 during a multi-card exchange session (network_edma_0 and collective schedulers 1..=5 must stay stock)"
            ),
            Self::DisallowedOverrideOperation { op, path, reason } => write!(
                f,
                "disallowed SCAL override operation for multi-card exchange session: op={op:?} path={path:?} ({reason})"
            ),
            Self::InvalidUnifiedSm2Pools(msg) => {
                write!(f, "invalid unified SM2 pool override: {msg}")
            }
        }
    }
}

impl std::error::Error for OwnershipConflict {}

/// Validate role exclusivity rules on `policy` (without inspecting files yet).
pub fn validate_policy_roles(policy: SessionPolicy) -> Result<(), OwnershipConflict> {
    if policy.card_count == 0 || policy.card_count > 8 {
        return Err(OwnershipConflict::InvalidCardCount(policy.card_count));
    }
    if policy.claims_exchange_domain() && policy.helper_nic_requested {
        return Err(OwnershipConflict::HelperNicConflict {
            card_count: policy.card_count,
            exchanges_enabled: policy.exchanges_enabled,
        });
    }
    if policy.claims_exchange_domain() && policy.network_edma_local_copy_requested {
        return Err(OwnershipConflict::NetworkEdmaConflict {
            card_count: policy.card_count,
            exchanges_enabled: policy.exchanges_enabled,
        });
    }
    Ok(())
}

/// Validate a [`SessionPolicy`] together with the active SCAL RFC 6902 override JSON bytes
/// **before** any accelerator device or SCAL library is initialized.
pub fn validate_session_ownership(
    policy: SessionPolicy,
    scal_override_json: Option<&[u8]>,
) -> Result<(), OwnershipConflict> {
    validate_policy_roles(policy)?;
    if !policy.claims_exchange_domain() {
        // Single-card non-exchange sessions keep existing helper roles and configs unchanged.
        return Ok(());
    }
    let Some(bytes) = scal_override_json else {
        return Err(OwnershipConflict::MissingExchangeNicOverride { found: None });
    };
    validate_scal_override_for_exchange(bytes, policy.require_unified_net_pools)
}

/// Validate a declarative [`crate::firmware::Overrides`] selection against [`SessionPolicy`]
/// before reading firmware files or opening any card.
pub fn validate_overrides_for_session(
    policy: SessionPolicy,
    overrides: &Overrides,
) -> Result<(), OwnershipConflict> {
    validate_policy_roles(policy)?;
    if !policy.claims_exchange_domain() {
        return Ok(());
    }
    let scaleup = overrides
        .image(Role::NicScaleUp)
        .map_err(|e| OwnershipConflict::InvalidOverrideJson(e.to_string()))?;
    let scaleout = overrides
        .image(Role::NicScaleOut)
        .map_err(|e| OwnershipConflict::InvalidOverrideJson(e.to_string()))?;
    if scaleout.source() != Source::Stock {
        return Err(OwnershipConflict::ConflictingNicScaleOutOverride {
            path: Role::NicScaleOut.pointer(),
            value: scaleout.filename().to_owned(),
        });
    }
    if scaleup.nic_discovery().is_some() {
        return Err(OwnershipConflict::HelperNicConflict {
            card_count: policy.card_count,
            exchanges_enabled: policy.exchanges_enabled,
        });
    }
    if scaleup.source() == Source::Stock {
        return Err(OwnershipConflict::MissingExchangeNicOverride {
            found: Some(scaleup.filename().to_owned()),
        });
    }
    if scaleup.filename() != EXCHANGE_NIC_FILENAME {
        return Err(OwnershipConflict::ConflictingNicScaleUpImage {
            found: scaleup.filename().to_owned(),
        });
    }
    for role in [
        Role::ScaleOutRecv,
        Role::ScaleOutSend,
        Role::GarbageReduction,
        Role::ScaleUpRecv,
        Role::ScaleUpSend,
        Role::EdmaNicPm,
        Role::EdmaNicSm,
        Role::EdmaNicSlave,
    ] {
        let img = overrides
            .image(role)
            .map_err(|e| OwnershipConflict::InvalidOverrideJson(e.to_string()))?;
        if img.source() != Source::Stock {
            return Err(OwnershipConflict::ConflictingNetworkEdmaOrSchedulerOverride {
                path: role.pointer(),
                value: img.filename().to_owned(),
            });
        }
    }
    if policy.require_unified_net_pools && !overrides.net_pools() {
        return Err(OwnershipConflict::InvalidUnifiedSm2Pools(
            "multi-card unified session requires Overrides::set_net_pools(true)".into(),
        ));
    }
    Ok(())
}

/// Validate a resolved [`crate::firmware::Plan`] against [`SessionPolicy`] before
/// staging or loading SCAL.
pub fn validate_plan_for_session(
    policy: SessionPolicy,
    plan: &Plan,
) -> Result<(), OwnershipConflict> {
    validate_policy_roles(policy)?;

    let scaleup = plan.image(Role::NicScaleUp);
    let scaleout = plan.image(Role::NicScaleOut);
    let has_helper_nic = scaleup.nic_discovery().is_some()
        || scaleout.nic_discovery().is_some()
        || (scaleup.source() != Source::Stock && scaleup.filename() != EXCHANGE_NIC_FILENAME)
        || scaleout.source() != Source::Stock;

    if !policy.claims_exchange_domain() {
        return Ok(());
    }
    if has_helper_nic {
        if scaleout.source() != Source::Stock {
            return Err(OwnershipConflict::ConflictingNicScaleOutOverride {
                path: Role::NicScaleOut.pointer(),
                value: scaleout.filename().to_owned(),
            });
        }
        if scaleup.nic_discovery().is_some() {
            return Err(OwnershipConflict::HelperNicConflict {
                card_count: policy.card_count,
                exchanges_enabled: policy.exchanges_enabled,
            });
        }
        return Err(OwnershipConflict::ConflictingNicScaleUpImage {
            found: scaleup.filename().to_owned(),
        });
    }
    if scaleup.source() == Source::Stock || scaleup.filename() != EXCHANGE_NIC_FILENAME {
        return Err(OwnershipConflict::MissingExchangeNicOverride {
            found: Some(scaleup.filename().to_owned()),
        });
    }

    for role in [
        Role::ScaleOutRecv,
        Role::ScaleOutSend,
        Role::GarbageReduction,
        Role::ScaleUpRecv,
        Role::ScaleUpSend,
        Role::EdmaNicPm,
        Role::EdmaNicSm,
        Role::EdmaNicSlave,
    ] {
        let img = plan.image(role);
        if img.source() != Source::Stock {
            return Err(OwnershipConflict::ConflictingNetworkEdmaOrSchedulerOverride {
                path: role.pointer(),
                value: img.filename().to_owned(),
            });
        }
    }

    if policy.require_unified_net_pools {
        validate_scal_override_for_exchange(plan.patch_json().as_bytes(), true)?;
    }
    Ok(())
}

/// Inspect an RFC 6902 SCAL override JSON document for multi-card exchange compliance
/// using a **strict allowlist** of permitted modifying operations.
///
/// Permitted modifying operations (all other `op`/`path` combinations — including parent
/// replacements, array insertions/removals that shift indices, `move`/`copy`/`remove`, and
/// indexed mutations inside SM2 pool arrays — are refused fail-closed):
/// - `replace /gaudi2/cores/engine_clusters/6/binary_name` -> `"eng_g2cf_nic_scale_up"` (required)
/// - `replace` of compute/local `binary_name` on `schedulers/0` and `engine_clusters/{0,1,2,4,5,8}`
/// - `replace /gaudi2/memory/tpc_barrier_in_sram` -> `false`
/// - `replace /gaudi2/memory/control_cores_memory_pools/2/size` -> `224`
/// - `add /gaudi2/sync/sync_managers/2/sos_pools/-` (exact approved pool objects only)
/// - `add /gaudi2/sync/sync_managers/2/monitors_pools/-` (exact approved pool objects only)
pub fn validate_scal_override_for_exchange(
    json_bytes: &[u8],
    require_unified_net_pools: bool,
) -> Result<(), OwnershipConflict> {
    const ALLOWED_COMPUTE_LOCAL_BINARY_PATHS: &[&str] = &[
        "/gaudi2/cores/schedulers/0/binary_name",
        "/gaudi2/cores/engine_clusters/0/binary_name",
        "/gaudi2/cores/engine_clusters/1/binary_name",
        "/gaudi2/cores/engine_clusters/2/binary_name",
        "/gaudi2/cores/engine_clusters/4/binary_name",
        "/gaudi2/cores/engine_clusters/5/binary_name",
        "/gaudi2/cores/engine_clusters/8/binary_name",
    ];

    let ops = parse_patch_ops(json_bytes)?;
    let mut nic_scaleup_replace: Option<String> = None;
    let mut seen_replace_paths: BTreeSet<String> = BTreeSet::new();
    let mut saw_edit = false;
    let mut has_sm2_sos_whole_guard = false;
    let mut has_sm2_mon_whole_guard = false;
    let mut added_sos: Vec<PoolDecl> = Vec::new();
    let mut added_mons: Vec<PoolDecl> = Vec::new();

    for op in &ops {
        if op.op == "test" {
            if saw_edit {
                return Err(OwnershipConflict::DisallowedOverrideOperation {
                    op: op.op.clone(),
                    path: op.path.clone(),
                    reason: "op:\"test\" guards must precede every modifying operation".into(),
                });
            }
            if op.path == "/gaudi2/sync/sync_managers/2/sos_pools" {
                has_sm2_sos_whole_guard =
                    verify_stock_sm2_pool_array(&op.value, STOCK_SM2_SOB_END)?;
            } else if op.path == "/gaudi2/sync/sync_managers/2/monitors_pools" {
                has_sm2_mon_whole_guard =
                    verify_stock_sm2_pool_array(&op.value, STOCK_SM2_MON_END)?;
            }
            continue;
        }
        saw_edit = true;

        // Only `add` and `replace` may modify the document; `remove`, `move`, `copy`, etc.
        // are unconditionally refused.
        if op.op != "add" && op.op != "replace" {
            return Err(OwnershipConflict::DisallowedOverrideOperation {
                op: op.op.clone(),
                path: op.path.clone(),
                reason: "only allowlisted 'add' and 'replace' operations are permitted in multi-card exchange overrides".into(),
            });
        }

        // Preserve specific conflict diagnostics for reserved network/NIC/scheduler paths.
        if op.path == "/gaudi2/cores/engine_clusters/6"
            || op.path.starts_with("/gaudi2/cores/engine_clusters/6/")
        {
            let val = op.value.as_str().unwrap_or("<non-string>").to_owned();
            if op.op != "replace"
                || op.path != "/gaudi2/cores/engine_clusters/6/binary_name"
                || val != EXCHANGE_NIC_BINARY_STEM
            {
                return Err(OwnershipConflict::ConflictingNicScaleUpImage { found: val });
            }
            if !seen_replace_paths.insert(op.path.clone()) {
                return Err(OwnershipConflict::DisallowedOverrideOperation {
                    op: op.op.clone(),
                    path: op.path.clone(),
                    reason: "duplicate replace of nic_scaleup binary_name".into(),
                });
            }
            nic_scaleup_replace = Some(val);
            continue;
        }
        if op.path == "/gaudi2/cores/engine_clusters/7"
            || op.path.starts_with("/gaudi2/cores/engine_clusters/7/")
        {
            return Err(OwnershipConflict::ConflictingNicScaleOutOverride {
                path: op.path.clone(),
                value: op.value.compact(),
            });
        }
        if op.path == "/gaudi2/cores/engine_clusters/3"
            || op.path.starts_with("/gaudi2/cores/engine_clusters/3/")
            || is_collective_scheduler_path(&op.path)
        {
            return Err(OwnershipConflict::ConflictingNetworkEdmaOrSchedulerOverride {
                path: op.path.clone(),
                value: op.value.compact(),
            });
        }

        // Strict allowlist for all remaining modifying operations.
        if op.op == "add" && op.path == "/gaudi2/sync/sync_managers/2/sos_pools/-" {
            added_sos.push(parse_pool_decl(&op.value, "sos_pools")?);
        } else if op.op == "add" && op.path == "/gaudi2/sync/sync_managers/2/monitors_pools/-" {
            added_mons.push(parse_pool_decl(&op.value, "monitors_pools")?);
        } else if op.op == "replace"
            && ALLOWED_COMPUTE_LOCAL_BINARY_PATHS.contains(&op.path.as_str())
        {
            let Some(stem) = op.value.as_str() else {
                return Err(OwnershipConflict::DisallowedOverrideOperation {
                    op: op.op.clone(),
                    path: op.path.clone(),
                    reason: "binary_name replacement value must be a JSON string".into(),
                });
            };
            if !is_safe_binary_stem(stem) {
                return Err(OwnershipConflict::DisallowedOverrideOperation {
                    op: op.op.clone(),
                    path: op.path.clone(),
                    reason: format!("invalid binary_name stem {stem:?}"),
                });
            }
            if !seen_replace_paths.insert(op.path.clone()) {
                return Err(OwnershipConflict::DisallowedOverrideOperation {
                    op: op.op.clone(),
                    path: op.path.clone(),
                    reason: "duplicate replace on same binary_name path".into(),
                });
            }
        } else if op.op == "replace" && op.path == "/gaudi2/memory/tpc_barrier_in_sram" {
            if op.value != JsonVal::Bool(false) {
                return Err(OwnershipConflict::DisallowedOverrideOperation {
                    op: op.op.clone(),
                    path: op.path.clone(),
                    reason: "tpc_barrier_in_sram override may only set false".into(),
                });
            }
            if !seen_replace_paths.insert(op.path.clone()) {
                return Err(OwnershipConflict::DisallowedOverrideOperation {
                    op: op.op.clone(),
                    path: op.path.clone(),
                    reason: "duplicate replace of tpc_barrier_in_sram".into(),
                });
            }
        } else if op.op == "replace"
            && op.path == "/gaudi2/memory/control_cores_memory_pools/2/size"
        {
            if op.value != JsonVal::Num(224) {
                return Err(OwnershipConflict::DisallowedOverrideOperation {
                    op: op.op.clone(),
                    path: op.path.clone(),
                    reason: "hbm_shared size override may only set 224".into(),
                });
            }
            if !seen_replace_paths.insert(op.path.clone()) {
                return Err(OwnershipConflict::DisallowedOverrideOperation {
                    op: op.op.clone(),
                    path: op.path.clone(),
                    reason: "duplicate replace of hbm_shared size".into(),
                });
            }
        } else {
            // Everything outside the strict allowlist is refused (parent replacements,
            // array element insertions/removals, indexed edits inside SM2 pools, etc.).
            return Err(OwnershipConflict::DisallowedOverrideOperation {
                op: op.op.clone(),
                path: op.path.clone(),
                reason: "path or operation is outside the strict multi-card exchange override allowlist".into(),
            });
        }
    }

    if nic_scaleup_replace.as_deref() != Some(EXCHANGE_NIC_BINARY_STEM) {
        return Err(OwnershipConflict::MissingExchangeNicOverride {
            found: nic_scaleup_replace,
        });
    }

    for p in &added_sos {
        for ext in EXTERNAL_SINGLE_CARD_SOBS {
            if p.overlaps(ext, 1) {
                return Err(OwnershipConflict::InvalidUnifiedSm2Pools(format!(
                    "SM2 sos_pools: pool {} ({}+{}) overlaps external single-card SOB {ext}",
                    p.name, p.base_index, p.size
                )));
            }
        }
    }

    if require_unified_net_pools {
        if !has_sm2_sos_whole_guard || !has_sm2_mon_whole_guard {
            return Err(OwnershipConflict::InvalidUnifiedSm2Pools(
                "missing whole-array stock SM2 sos_pools or monitors_pools op:\"test\" guard"
                    .into(),
            ));
        }
        verify_unified_pool_set(
            &added_sos,
            STOCK_SM2_SOB_END,
            &[
                (COMPUTE_SOB_POOL_NAME, COMPUTE_SOB_BASE, COMPUTE_SOB_COUNT),
                (NET_SOB_POOL_NAME, NET_SOB_BASE, NET_SOB_COUNT),
            ],
            "SM2 sos_pools",
        )?;
        verify_unified_pool_set(
            &added_mons,
            STOCK_SM2_MON_END,
            &[
                (COMPUTE_MON_POOL_NAME, COMPUTE_MON_BASE, COMPUTE_MON_COUNT),
                (NET_MON_POOL_NAME, NET_MON_BASE, NET_MON_COUNT),
            ],
            "SM2 monitors_pools",
        )?;
    } else {
        // Even in legacy non-unified mode, appended SM2 pools must match a known disjoint set.
        if !added_sos.is_empty() {
            let legacy_ok = verify_unified_pool_set(
                &added_sos,
                STOCK_SM2_SOB_END,
                &[(
                    COMPUTE_SOB_POOL_NAME,
                    LEGACY_WTD_SOB_BASE,
                    LEGACY_WTD_SOB_COUNT,
                )],
                "SM2 sos_pools",
            )
            .is_ok();
            let unified_ok = verify_unified_pool_set(
                &added_sos,
                STOCK_SM2_SOB_END,
                &[
                    (COMPUTE_SOB_POOL_NAME, COMPUTE_SOB_BASE, COMPUTE_SOB_COUNT),
                    (NET_SOB_POOL_NAME, NET_SOB_BASE, NET_SOB_COUNT),
                ],
                "SM2 sos_pools",
            )
            .is_ok();
            let net_only_ok = verify_unified_pool_set(
                &added_sos,
                STOCK_SM2_SOB_END,
                &[(NET_SOB_POOL_NAME, NET_SOB_BASE, NET_SOB_COUNT)],
                "SM2 sos_pools",
            )
            .is_ok();
            if !legacy_ok && !unified_ok && !net_only_ok {
                return Err(OwnershipConflict::InvalidUnifiedSm2Pools(format!(
                    "SM2 sos_pools: unapproved pool additions {added_sos:?}"
                )));
            }
        }
        if !added_mons.is_empty() {
            let legacy_ok = verify_unified_pool_set(
                &added_mons,
                STOCK_SM2_MON_END,
                &[(
                    COMPUTE_MON_POOL_NAME,
                    LEGACY_WTD_MON_BASE,
                    LEGACY_WTD_MON_COUNT,
                )],
                "SM2 monitors_pools",
            )
            .is_ok();
            let unified_ok = verify_unified_pool_set(
                &added_mons,
                STOCK_SM2_MON_END,
                &[
                    (COMPUTE_MON_POOL_NAME, COMPUTE_MON_BASE, COMPUTE_MON_COUNT),
                    (NET_MON_POOL_NAME, NET_MON_BASE, NET_MON_COUNT),
                ],
                "SM2 monitors_pools",
            )
            .is_ok();
            let net_only_ok = verify_unified_pool_set(
                &added_mons,
                STOCK_SM2_MON_END,
                &[(NET_MON_POOL_NAME, NET_MON_BASE, NET_MON_COUNT)],
                "SM2 monitors_pools",
            )
            .is_ok();
            if !legacy_ok && !unified_ok && !net_only_ok {
                return Err(OwnershipConflict::InvalidUnifiedSm2Pools(format!(
                    "SM2 monitors_pools: unapproved pool additions {added_mons:?}"
                )));
            }
        }
    }

    Ok(())
}

fn is_safe_binary_stem(s: &str) -> bool {
    !s.is_empty()
        && s.bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

fn is_collective_scheduler_path(path: &str) -> bool {
    for idx in 1..=5u8 {
        let exact = format!("/gaudi2/cores/schedulers/{idx}");
        let prefix = format!("/gaudi2/cores/schedulers/{idx}/");
        if path == exact || path.starts_with(&prefix) {
            return true;
        }
    }
    false
}

/// Extracted SM2 pool declaration from an RFC 6902 patch.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PoolDecl {
    pub name: String,
    pub base_index: u32,
    pub size: u32,
}

impl PoolDecl {
    pub const fn end_exclusive(&self) -> u32 {
        self.base_index.saturating_add(self.size)
    }

    pub const fn overlaps(&self, other_base: u32, other_size: u32) -> bool {
        let a0 = self.base_index;
        let a1 = self.end_exclusive();
        let b0 = other_base;
        let b1 = other_base.saturating_add(other_size);
        a0 < b1 && b0 < a1
    }
}

/// Extract all SM2 `sos_pools` and `monitors_pools` additions from any RFC 6902 override JSON.
pub fn extract_added_sm2_pools(
    json_bytes: &[u8],
) -> Result<(Vec<PoolDecl>, Vec<PoolDecl>), OwnershipConflict> {
    let ops = parse_patch_ops(json_bytes)?;
    let mut sos = Vec::new();
    let mut mons = Vec::new();
    for op in &ops {
        if op.op == "add" && op.path == "/gaudi2/sync/sync_managers/2/sos_pools/-" {
            sos.push(parse_pool_decl(&op.value, "sos_pools")?);
        } else if op.op == "add" && op.path == "/gaudi2/sync/sync_managers/2/monitors_pools/-" {
            mons.push(parse_pool_decl(&op.value, "monitors_pools")?);
        }
    }
    Ok((sos, mons))
}

fn verify_stock_sm2_pool_array(val: &JsonVal, expected_end: u32) -> Result<bool, OwnershipConflict> {
    let JsonVal::Array(items) = val else {
        return Err(OwnershipConflict::InvalidUnifiedSm2Pools(
            "SM2 stock pool guard is not a JSON array".into(),
        ));
    };
    let mut cursor = 0u32;
    for item in items {
        let decl = parse_pool_decl(item, "stock SM2 guard")?;
        if decl.base_index != cursor || decl.size == 0 {
            return Err(OwnershipConflict::InvalidUnifiedSm2Pools(format!(
                "non-contiguous stock SM2 pool {} ({}+{}, expected base {cursor})",
                decl.name, decl.base_index, decl.size
            )));
        }
        cursor = decl.end_exclusive();
    }
    Ok(cursor == expected_end)
}

fn verify_unified_pool_set(
    decls: &[PoolDecl],
    stock_end: u32,
    required: &[(&str, u32, u32)],
    label: &str,
) -> Result<(), OwnershipConflict> {
    if decls.len() != required.len() {
        return Err(OwnershipConflict::InvalidUnifiedSm2Pools(format!(
            "{label}: expected {} added pools, found {}",
            required.len(),
            decls.len()
        )));
    }
    for (i, d) in decls.iter().enumerate() {
        if d.base_index < stock_end {
            return Err(OwnershipConflict::InvalidUnifiedSm2Pools(format!(
                "{label}: pool {} ({}+{}) overlaps stock range 0..{stock_end}",
                d.name, d.base_index, d.size
            )));
        }
        for other in &decls[i + 1..] {
            if d.overlaps(other.base_index, other.size) {
                return Err(OwnershipConflict::InvalidUnifiedSm2Pools(format!(
                    "{label}: pool {} overlaps {}",
                    d.name, other.name
                )));
            }
        }
    }
    for &(name, base, size) in required {
        if !decls
            .iter()
            .any(|d| d.name == name && d.base_index == base && d.size == size)
        {
            return Err(OwnershipConflict::InvalidUnifiedSm2Pools(format!(
                "{label}: missing exact pool {name} ({base}+{size})"
            )));
        }
    }
    Ok(())
}

fn parse_pool_decl(val: &JsonVal, ctx: &str) -> Result<PoolDecl, OwnershipConflict> {
    let JsonVal::Object(map) = val else {
        return Err(OwnershipConflict::InvalidUnifiedSm2Pools(format!(
            "{ctx}: pool entry is not a JSON object"
        )));
    };
    if map.len() != 3 {
        return Err(OwnershipConflict::InvalidUnifiedSm2Pools(format!(
            "{ctx}: pool entry must contain exactly name, base_index, size (found {} keys)",
            map.len()
        )));
    }
    let name = map
        .get("name")
        .and_then(JsonVal::as_str)
        .ok_or_else(|| OwnershipConflict::InvalidUnifiedSm2Pools(format!("{ctx}: missing name")))?
        .to_owned();
    let base_index = map
        .get("base_index")
        .and_then(JsonVal::as_u32)
        .ok_or_else(|| {
            OwnershipConflict::InvalidUnifiedSm2Pools(format!("{ctx}: missing base_index"))
        })?;
    let size = map
        .get("size")
        .and_then(JsonVal::as_u32)
        .ok_or_else(|| OwnershipConflict::InvalidUnifiedSm2Pools(format!("{ctx}: missing size")))?;
    Ok(PoolDecl {
        name,
        base_index,
        size,
    })
}

// ---------- Minimal zero-dependency RFC 6902 JSON parser ----------

#[derive(Clone, Debug, PartialEq)]
enum JsonVal {
    Null,
    Bool(bool),
    Num(u64),
    Str(String),
    Array(Vec<JsonVal>),
    Object(BTreeMap<String, JsonVal>),
}

impl JsonVal {
    fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s),
            _ => None,
        }
    }

    fn as_u32(&self) -> Option<u32> {
        match self {
            Self::Num(n) => u32::try_from(*n).ok(),
            _ => None,
        }
    }

    fn compact(&self) -> String {
        match self {
            Self::Null => "null".into(),
            Self::Bool(b) => b.to_string(),
            Self::Num(n) => n.to_string(),
            Self::Str(s) => format!("\"{s}\""),
            Self::Array(a) => format!(
                "[{}]",
                a.iter().map(Self::compact).collect::<Vec<_>>().join(",")
            ),
            Self::Object(m) => format!(
                "{{{}}}",
                m.iter()
                    .map(|(k, v)| format!("\"{k}\":{}", v.compact()))
                    .collect::<Vec<_>>()
                    .join(",")
            ),
        }
    }
}

struct PatchOp {
    op: String,
    path: String,
    value: JsonVal,
}

struct JsonParser<'a> {
    src: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(src: &'a [u8]) -> Self {
        Self { src, pos: 0 }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.src.len() && self.src[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.src.get(self.pos).copied()
    }

    fn expect(&mut self, ch: u8) -> Result<(), OwnershipConflict> {
        self.skip_ws();
        if self.src.get(self.pos) == Some(&ch) {
            self.pos += 1;
            Ok(())
        } else {
            Err(OwnershipConflict::InvalidOverrideJson(format!(
                "expected '{}' at byte {}",
                ch as char, self.pos
            )))
        }
    }

    fn parse_string(&mut self) -> Result<String, OwnershipConflict> {
        self.expect(b'"')?;
        let mut out = String::new();
        while self.pos < self.src.len() {
            let b = self.src[self.pos];
            self.pos += 1;
            match b {
                b'"' => return Ok(out),
                b'\\' => {
                    let esc = *self.src.get(self.pos).ok_or_else(|| {
                        OwnershipConflict::InvalidOverrideJson("unterminated escape".into())
                    })?;
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        _ => {
                            return Err(OwnershipConflict::InvalidOverrideJson(format!(
                                "unsupported string escape '\\{}'",
                                esc as char
                            )));
                        }
                    }
                }
                c if c.is_ascii() && !c.is_ascii_control() => out.push(c as char),
                _ => {
                    return Err(OwnershipConflict::InvalidOverrideJson(format!(
                        "unexpected byte {b:#x} in JSON string"
                    )));
                }
            }
        }
        Err(OwnershipConflict::InvalidOverrideJson(
            "unterminated string".into(),
        ))
    }

    fn parse_number(&mut self) -> Result<u64, OwnershipConflict> {
        self.skip_ws();
        let start = self.pos;
        while self.pos < self.src.len() && self.src[self.pos].is_ascii_digit() {
            self.pos += 1;
        }
        if self.pos == start {
            return Err(OwnershipConflict::InvalidOverrideJson(format!(
                "expected number at byte {}",
                self.pos
            )));
        }
        let s = std::str::from_utf8(&self.src[start..self.pos])
            .map_err(|e| OwnershipConflict::InvalidOverrideJson(e.to_string()))?;
        s.parse::<u64>()
            .map_err(|e| OwnershipConflict::InvalidOverrideJson(e.to_string()))
    }

    fn parse_value(&mut self) -> Result<JsonVal, OwnershipConflict> {
        match self.peek() {
            Some(b'"') => Ok(JsonVal::Str(self.parse_string()?)),
            Some(b'[') => {
                self.pos += 1;
                let mut items = Vec::new();
                if self.peek() == Some(b']') {
                    self.pos += 1;
                    return Ok(JsonVal::Array(items));
                }
                loop {
                    items.push(self.parse_value()?);
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b']') => {
                            self.pos += 1;
                            return Ok(JsonVal::Array(items));
                        }
                        _ => {
                            return Err(OwnershipConflict::InvalidOverrideJson(format!(
                                "expected ',' or ']' at byte {}",
                                self.pos
                            )));
                        }
                    }
                }
            }
            Some(b'{') => {
                self.pos += 1;
                let mut map = BTreeMap::new();
                if self.peek() == Some(b'}') {
                    self.pos += 1;
                    return Ok(JsonVal::Object(map));
                }
                loop {
                    let k = self.parse_string()?;
                    self.expect(b':')?;
                    let v = self.parse_value()?;
                    map.insert(k, v);
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b'}') => {
                            self.pos += 1;
                            return Ok(JsonVal::Object(map));
                        }
                        _ => {
                            return Err(OwnershipConflict::InvalidOverrideJson(format!(
                                "expected ',' or '}}' at byte {}",
                                self.pos
                            )));
                        }
                    }
                }
            }
            Some(b't') if self.src[self.pos..].starts_with(b"true") => {
                self.pos += 4;
                Ok(JsonVal::Bool(true))
            }
            Some(b'f') if self.src[self.pos..].starts_with(b"false") => {
                self.pos += 5;
                Ok(JsonVal::Bool(false))
            }
            Some(b'n') if self.src[self.pos..].starts_with(b"null") => {
                self.pos += 4;
                Ok(JsonVal::Null)
            }
            Some(b'0'..=b'9') => Ok(JsonVal::Num(self.parse_number()?)),
            other => Err(OwnershipConflict::InvalidOverrideJson(format!(
                "unexpected token {other:?} at byte {}",
                self.pos
            ))),
        }
    }
}

fn parse_patch_ops(json_bytes: &[u8]) -> Result<Vec<PatchOp>, OwnershipConflict> {
    let mut p = JsonParser::new(json_bytes);
    let root = p.parse_value()?;
    if p.peek().is_some() {
        return Err(OwnershipConflict::InvalidOverrideJson(format!(
            "trailing bytes at {}",
            p.pos
        )));
    }
    let JsonVal::Array(items) = root else {
        return Err(OwnershipConflict::InvalidOverrideJson(
            "RFC 6902 patch root must be a JSON array".into(),
        ));
    };
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let JsonVal::Object(mut obj) = item else {
            return Err(OwnershipConflict::InvalidOverrideJson(
                "patch operation must be a JSON object".into(),
            ));
        };
        let op = obj
            .remove("op")
            .and_then(|v| v.as_str().map(str::to_owned))
            .ok_or_else(|| OwnershipConflict::InvalidOverrideJson("missing 'op'".into()))?;
        let path = obj
            .remove("path")
            .and_then(|v| v.as_str().map(str::to_owned))
            .ok_or_else(|| OwnershipConflict::InvalidOverrideJson("missing 'path'".into()))?;
        let value = obj.remove("value").unwrap_or(JsonVal::Null);
        if let Some(from_val) = obj.remove("from") {
            if from_val.as_str().is_none() {
                return Err(OwnershipConflict::InvalidOverrideJson(
                    "'from' must be a JSON string".into(),
                ));
            }
        }
        if let Some(extra) = obj.keys().next() {
            return Err(OwnershipConflict::InvalidOverrideJson(format!(
                "unexpected patch operation key '{extra}'"
            )));
        }
        out.push(PatchOp { op, path, value });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::firmware::{Abi, Base, Choice, External, NicDiscovery, Overrides};
    use crate::runtime::collective::nic_card::NIC_WTD_CONFIG;
    use g2cf_proto::arc_engine::ENGINE_ARC_HBM_IMAGE_SIZE;
    use g2cf_proto::crypto::sha256;
    use std::path::PathBuf;

    fn fake_engine_wrapper(magic: u32, caps: u32) -> Vec<u8> {
        let uuid = [0x8535bf20u32, 0x8e5640a3, 0xa4eaa098, 0x2c1b6df2];
        let dccm = 0x8000usize;
        let hbm = dccm + 44;
        let mut raw = vec![0u8; hbm + ENGINE_ARC_HBM_IMAGE_SIZE as usize];
        let words = [26u32, 2, 0, ENGINE_ARC_HBM_IMAGE_SIZE, hbm as u32, dccm as u32, 44];
        for (i, w) in uuid.into_iter().chain(words).enumerate() {
            raw[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        raw.copy_within(..44, hbm + 0x38000);
        raw[hbm..hbm + 8].copy_from_slice(&[0, 1, 0, 0x40, 16, 1, 0, 0x40]);
        for (i, w) in [magic, 1u32, caps, 0x3000].into_iter().enumerate() {
            raw[hbm + 128 + i * 4..hbm + 132 + i * 4].copy_from_slice(&w.to_le_bytes());
        }
        raw
    }

    #[test]
    fn compute_net_preserves_every_stock_dag_edit_and_adds_only_nic_and_sync_pools() {
        let edits = |bytes: &[u8]| parse_patch_ops(bytes).unwrap().into_iter()
            .filter(|op| op.op != "test").map(|op| (op.op,op.path,op.value)).collect::<Vec<_>>();
        let stock = edits(crate::runtime::CONFIG);
        let mut net = edits(COMPUTE_NET_CONFIG);
        for change in stock {
            let i = net.iter().position(|op| op == &change).expect("missing stock DAG edit");
            net.remove(i);
        }
        assert_eq!(net.len(),3);
        for (i,pool) in ["sos_pools","monitors_pools"].iter().enumerate() {
            assert_eq!(net[i].0,"add");
            assert_eq!(net[i].1,format!("/gaudi2/sync/sync_managers/2/{pool}/-"));
        }
        assert_eq!(net[2].0,"replace");
        assert_eq!(net[2].1,"/gaudi2/cores/engine_clusters/6/binary_name");
        assert_eq!(net[2].2.as_str(),Some(EXCHANGE_NIC_BINARY_STEM));
        // Verify the complete guards and exact pool bounds independently.
        validate_session_ownership(SessionPolicy::multi_card_exchange(4,true),Some(COMPUTE_NET_CONFIG)).unwrap();
    }

    #[test]
    fn unified_configs_are_valid_disjoint_and_keep_network_domain_stock() {
        for (name, bytes) in [
            ("compute-net.json", COMPUTE_NET_CONFIG),
            ("compute-net-wide.json", COMPUTE_NET_WIDE_CONFIG),
            ("mme-sram-net.json", MME_SRAM_NET_CONFIG),
            ("mme-sram-net-wide.json", MME_SRAM_NET_WIDE_CONFIG),
            ("combined-net.json", COMBINED_NET_CONFIG),
        ] {
            for cards in [2usize, 4, 8] {
                validate_session_ownership(SessionPolicy::multi_card_exchange(cards, true), Some(bytes))
                    .unwrap_or_else(|e| panic!("{name} failed for {cards} cards: {e}"));
            }
        }
        // Legacy nic-wtd.json stays accepted when unified net pools are not required,
        // and rejected when unified net pools ARE required.
        validate_session_ownership(SessionPolicy::multi_card_exchange(2, false), Some(NIC_WTD_CONFIG))
            .unwrap();
        assert!(matches!(
            validate_session_ownership(SessionPolicy::multi_card_exchange(2, true), Some(NIC_WTD_CONFIG)),
            Err(OwnershipConflict::InvalidUnifiedSm2Pools(_))
        ));
    }

    #[test]
    fn no_existing_scal_override_uses_frozen_net_sm2_ranges() {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let mut checked = 0usize;
        let unified_names = [
            "compute-net.json",
            "compute-net-wide.json",
            "mme-sram-net.json",
            "mme-sram-net-wide.json",
            "combined-net.json",
        ];
        for entry in std::fs::read_dir(&dir).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().and_then(|s| s.to_str()) != Some("json") {
                continue;
            }
            let fname = path.file_name().unwrap().to_str().unwrap();
            let bytes = std::fs::read(&path).unwrap();
            let (sos, mons) = extract_added_sm2_pools(&bytes)
                .unwrap_or_else(|e| panic!("failed to parse {fname}: {e}"));
            checked += 1;

            if unified_names.contains(&fname) {
                // Unified configs MUST add exact compute + frozen net pools.
                assert_eq!(sos.len(), 2, "{fname} sos");
                assert_eq!(mons.len(), 2, "{fname} mons");
                assert!(sos.iter().any(|p| p.name == NET_SOB_POOL_NAME
                    && p.base_index == NET_SOB_BASE
                    && p.size == NET_SOB_COUNT));
                assert!(mons.iter().any(|p| p.name == NET_MON_POOL_NAME
                    && p.base_index == NET_MON_BASE
                    && p.size == NET_MON_COUNT));
                continue;
            }

            // Every other existing JSON config MUST stay completely disjoint from
            // g2cf_net_sos (768..=831), g2cf_net_monitors (768..=815), and external 4000..=4001!
            for p in &sos {
                assert!(
                    !p.overlaps(NET_SOB_BASE, NET_SOB_COUNT),
                    "existing config {fname} SOB pool {:?} collides with g2cf_net_sos 768..=831",
                    p
                );
                for ext in EXTERNAL_SINGLE_CARD_SOBS {
                    assert!(
                        !p.overlaps(ext, 1),
                        "existing config {fname} SOB pool {:?} collides with external single-card SOB {ext}",
                        p
                    );
                }
            }
            for p in &mons {
                assert!(
                    !p.overlaps(NET_MON_BASE, NET_MON_COUNT),
                    "existing config {fname} monitor pool {:?} collides with g2cf_net_monitors 768..=815",
                    p
                );
            }
        }
        assert!(checked >= 20, "expected >= 20 JSON configs in crates/g2cf-exec, found {checked}");
    }

    #[test]
    fn ownership_refuses_all_multi_card_helper_and_network_edma_conflicts() {
        // 1. Multi-card session + helper NIC override in SCAL JSON -> refused before device open.
        let helper_nic_json = br#"[
            {"op":"replace","path":"/gaudi2/cores/engine_clusters/6/binary_name","value":"eng_helper_nic"}
        ]"#;
        let err = validate_session_ownership(
            SessionPolicy::multi_card_exchange(2, false),
            Some(helper_nic_json),
        )
        .unwrap_err();
        assert!(matches!(err, OwnershipConflict::ConflictingNicScaleUpImage { ref found } if found == "eng_helper_nic"));
        assert!(err.to_string().contains("eng_helper_nic"));

        // 2. Multi-card session + helper role requested alongside exchanges -> refused.
        let err = validate_session_ownership(
            SessionPolicy {
                card_count: 2,
                exchanges_enabled: true,
                helper_nic_requested: true,
                network_edma_local_copy_requested: false,
                require_unified_net_pools: true,
            },
            Some(COMPUTE_NET_CONFIG),
        )
        .unwrap_err();
        assert!(matches!(err, OwnershipConflict::HelperNicConflict { card_count: 2, exchanges_enabled: true }));

        // 3. Reverse direction: helper-role open on a session with exchanges enabled -> refused.
        let err = validate_session_ownership(
            SessionPolicy {
                card_count: 1,
                exchanges_enabled: true,
                helper_nic_requested: true,
                network_edma_local_copy_requested: false,
                require_unified_net_pools: false,
            },
            Some(COMPUTE_NET_CONFIG),
        )
        .unwrap_err();
        assert!(matches!(err, OwnershipConflict::HelperNicConflict { card_count: 1, exchanges_enabled: true }));

        // 4. Multi-card session requesting local copy on network_edma_0 -> refused.
        let err = validate_session_ownership(
            SessionPolicy {
                card_count: 4,
                exchanges_enabled: true,
                helper_nic_requested: false,
                network_edma_local_copy_requested: true,
                require_unified_net_pools: true,
            },
            Some(COMPUTE_NET_CONFIG),
        )
        .unwrap_err();
        assert!(matches!(err, OwnershipConflict::NetworkEdmaConflict { card_count: 4, .. }));

        // 5. Multi-card session with custom network_edma_0 or collective scheduler override -> refused.
        for bad_path in [
            "/gaudi2/cores/engine_clusters/3/binary_name",
            "/gaudi2/cores/engine_clusters/3/engines/1/binary_name",
            "/gaudi2/cores/engine_clusters/3/engines/2/binary_name",
            "/gaudi2/cores/schedulers/1/binary_name",
            "/gaudi2/cores/schedulers/5/binary_name",
        ] {
            let patch = format!(
                r#"[
                    {{"op":"replace","path":"/gaudi2/cores/engine_clusters/6/binary_name","value":"eng_g2cf_nic_scale_up"}},
                    {{"op":"replace","path":"{bad_path}","value":"eng_custom_local"}}
                ]"#
            );
            let err = validate_session_ownership(
                SessionPolicy::multi_card_exchange(2, false),
                Some(patch.as_bytes()),
            )
            .unwrap_err();
            assert!(
                matches!(err, OwnershipConflict::ConflictingNetworkEdmaOrSchedulerOverride { ref path, .. } if path == bad_path),
                "expected refusal on {bad_path}, got {err:?}"
            );
        }

        // 6. Multi-card session with custom nic_scaleout override -> refused (all 24 NIC ARCs reserved).
        let bad_scaleout = br#"[
            {"op":"replace","path":"/gaudi2/cores/engine_clusters/6/binary_name","value":"eng_g2cf_nic_scale_up"},
            {"op":"replace","path":"/gaudi2/cores/engine_clusters/7/binary_name","value":"eng_helper_out"}
        ]"#;
        let err = validate_session_ownership(
            SessionPolicy::multi_card_exchange(2, false),
            Some(bad_scaleout),
        )
        .unwrap_err();
        assert!(matches!(err, OwnershipConflict::ConflictingNicScaleOutOverride { .. }));

        // 7. Single-card session with helper NIC role & network_edma_0 local copy -> ALLOWED unchanged!
        validate_session_ownership(SessionPolicy::single_card_helper(true), Some(helper_nic_json))
            .unwrap();
        validate_session_ownership(SessionPolicy::single_card_helper(false), None).unwrap();
    }

    #[test]
    fn firmware_plan_ownership_refusals_and_net_pools_opt_in() {
        let exchange_nic =
            fake_engine_wrapper(g2cf_proto::network::MAGIC, g2cf_proto::network::wtd::CAP_WTD);
        let helper_nic = fake_engine_wrapper(0x4845_4c50, 1);

        let helper_ext = External::new(
            "helper_nic.bin",
            sha256(&helper_nic),
            Abi {
                magic: 0x4845_4c50,
                version: 1,
                caps: 1,
                control_offset: 0x3000,
            },
        )
        .unwrap()
        .with_nic_discovery(NicDiscovery {
            words: 16,
            heartbeat_word: 5,
        })
        .unwrap();

        let exchange_ext = External::new(
            EXCHANGE_NIC_FILENAME,
            sha256(&exchange_nic),
            Abi {
                magic: g2cf_proto::network::MAGIC,
                version: 1,
                caps: g2cf_proto::network::wtd::CAP_WTD,
                control_offset: 0x3000,
            },
        )
        .unwrap();

        // 1. Single-card helper plan: allowed on 1 card, refused on 2+ cards or with exchanges!
        let mut o_helper = Overrides::new(Base::Stock);
        o_helper.set_layout(crate::firmware::Layout::FullSram);
        o_helper
            .set(Role::NicScaleUp, Choice::External(helper_ext))
            .unwrap();
        let plan_helper = o_helper.plan_for_offline_test().unwrap();
        // Existing patch_json without net_pools must NOT contain g2cf_net_sos.
        assert!(!plan_helper.net_pools());
        assert!(!plan_helper.patch_json().contains(NET_SOB_POOL_NAME));
        assert!(!plan_helper.manifest_json().contains("net_pools"));
        validate_overrides_for_session(SessionPolicy::single_card_helper(false), &o_helper)
            .unwrap();
        validate_plan_for_session(SessionPolicy::single_card_helper(false), &plan_helper).unwrap();
        assert!(matches!(
            validate_overrides_for_session(SessionPolicy::multi_card_exchange(2, false), &o_helper),
            Err(OwnershipConflict::HelperNicConflict { .. })
        ));
        assert!(matches!(
            validate_plan_for_session(SessionPolicy::multi_card_exchange(2, false), &plan_helper),
            Err(OwnershipConflict::HelperNicConflict { .. })
        ));

        // 2. Multi-card unified exchange plan with opt-in net_pools(true): accepted!
        let mut o_exch = Overrides::new(Base::G2cfCompute);
        o_exch.set_net_pools(true);
        o_exch
            .set(Role::NicScaleUp, Choice::External(exchange_ext.clone()))
            .unwrap();
        let plan_exch = o_exch.plan_for_offline_test().unwrap();
        assert!(plan_exch.net_pools());
        let patch = plan_exch.patch_json();
        assert!(patch.contains(NET_SOB_POOL_NAME));
        assert!(patch.contains(NET_MON_POOL_NAME));
        // Every op:"test" guard must precede every op:"add" / op:"replace" edit.
        let lines: Vec<&str> = patch.lines().collect();
        let first_edit = lines
            .iter()
            .position(|l| l.contains(r#""op":"add""#) || l.contains(r#""op":"replace""#))
            .unwrap();
        let last_test = lines
            .iter()
            .rposition(|l| l.contains(r#""op":"test""#))
            .unwrap();
        assert!(last_test < first_edit);
        assert!(plan_exch.manifest_json().contains(r#""net_pools":true"#));
        validate_overrides_for_session(SessionPolicy::multi_card_exchange(4, true), &o_exch)
            .unwrap();
        validate_plan_for_session(SessionPolicy::multi_card_exchange(4, true), &plan_exch).unwrap();

        // Single-card default (net_pools == false) leaves existing patches & manifests untouched.
        let mut o_single = Overrides::new(Base::G2cfCompute);
        assert!(!o_single.net_pools());
        let plan_default = o_single.plan_for_offline_test().unwrap();
        o_single.set_net_pools(false);
        let plan_explicit_false = o_single.plan_for_offline_test().unwrap();
        assert_eq!(plan_default.patch_json(), plan_explicit_false.patch_json());
        assert_eq!(plan_default.manifest_json(), plan_explicit_false.manifest_json());
        assert!(!plan_default.patch_json().contains(NET_SOB_POOL_NAME));
        assert!(!plan_default.patch_json().contains(NET_MON_POOL_NAME));

        // 3. Multi-card plan that also replaces network_edma_0 (Base::G2cfStockNic) -> refused!
        let mut o_edma = Overrides::new(Base::G2cfStockNic);
        o_edma.set_net_pools(true);
        o_edma
            .set(Role::NicScaleUp, Choice::External(exchange_ext))
            .unwrap();
        let plan_edma = o_edma.plan_for_offline_test().unwrap();
        assert!(matches!(
            validate_overrides_for_session(SessionPolicy::multi_card_exchange(2, true), &o_edma),
            Err(OwnershipConflict::ConflictingNetworkEdmaOrSchedulerOverride { .. })
        ));
        assert!(matches!(
            validate_plan_for_session(SessionPolicy::multi_card_exchange(2, true), &plan_edma),
            Err(OwnershipConflict::ConflictingNetworkEdmaOrSchedulerOverride { .. })
        ));
    }

    /// Helper that appends one extra RFC 6902 operation to `COMPUTE_NET_CONFIG` (which already
    /// carries valid guards, unified SM2 pools, and `nic_scaleup = eng_g2cf_nic_scale_up`).
    fn compute_net_plus(extra_op: &str) -> Vec<u8> {
        let base = std::str::from_utf8(COMPUTE_NET_CONFIG).unwrap().trim_end();
        let without_close = base.strip_suffix(']').unwrap().trim_end();
        format!("{without_close},\n  {extra_op}\n]\n").into_bytes()
    }

    #[test]
    fn override_allowlist_refuses_parent_edit_bypass() {
        for op in [
            r#"{"op":"replace","path":"/gaudi2/cores/engine_clusters","value":[]}"#,
            r#"{"op":"replace","path":"/gaudi2/cores","value":{}}"#,
            r#"{"op":"replace","path":"/gaudi2/sync/sync_managers/2","value":{}}"#,
            r#"{"op":"replace","path":"/gaudi2/sync/sync_managers/2/sos_pools","value":[]}"#,
            r#"{"op":"replace","path":"/gaudi2","value":{}}"#,
        ] {
            let patch = compute_net_plus(op);
            for unified in [false, true] {
                let err = validate_session_ownership(
                    SessionPolicy::multi_card_exchange(2, unified),
                    Some(&patch),
                )
                .unwrap_err();
                assert!(
                    matches!(err, OwnershipConflict::DisallowedOverrideOperation { .. }),
                    "expected DisallowedOverrideOperation for {op} (unified={unified}), got {err:?}"
                );
            }
        }
    }

    #[test]
    fn override_allowlist_refuses_array_index_shift_add_or_remove() {
        for op in [
            r#"{"op":"add","path":"/gaudi2/cores/engine_clusters/0","value":{"name":"dummy"}}"#,
            r#"{"op":"add","path":"/gaudi2/cores/engine_clusters/-","value":{"name":"dummy"}}"#,
            r#"{"op":"remove","path":"/gaudi2/cores/engine_clusters/0"}"#,
            r#"{"op":"add","path":"/gaudi2/cores/schedulers/0","value":{"name":"dummy"}}"#,
            r#"{"op":"remove","path":"/gaudi2/cores/schedulers/0"}"#,
        ] {
            let patch = compute_net_plus(op);
            for unified in [false, true] {
                let err = validate_session_ownership(
                    SessionPolicy::multi_card_exchange(2, unified),
                    Some(&patch),
                )
                .unwrap_err();
                assert!(
                    matches!(err, OwnershipConflict::DisallowedOverrideOperation { .. }),
                    "expected DisallowedOverrideOperation for {op} (unified={unified}), got {err:?}"
                );
            }
        }
    }

    #[test]
    fn override_allowlist_refuses_move_and_copy_operations() {
        for op in [
            r#"{"op":"move","from":"/gaudi2/cores/engine_clusters/0/binary_name","path":"/gaudi2/cores/engine_clusters/6/binary_name"}"#,
            r#"{"op":"copy","from":"/gaudi2/cores/engine_clusters/0/binary_name","path":"/gaudi2/cores/engine_clusters/7/binary_name"}"#,
            r#"{"op":"move","from":"/gaudi2/cores/engine_clusters/0/binary_name","path":"/gaudi2/cores/engine_clusters/1/binary_name"}"#,
            r#"{"op":"copy","from":"/gaudi2/sync/sync_managers/2/sos_pools/0","path":"/gaudi2/sync/sync_managers/2/sos_pools/-"}"#,
        ] {
            let patch = compute_net_plus(op);
            for unified in [false, true] {
                let err = validate_session_ownership(
                    SessionPolicy::multi_card_exchange(2, unified),
                    Some(&patch),
                )
                .unwrap_err();
                assert!(
                    matches!(err, OwnershipConflict::DisallowedOverrideOperation { .. }),
                    "expected DisallowedOverrideOperation for {op} (unified={unified}), got {err:?}"
                );
            }
        }
    }

    #[test]
    fn override_allowlist_refuses_indexed_sm2_pool_replace_or_insert() {
        for op in [
            r#"{"op":"replace","path":"/gaudi2/sync/sync_managers/2/sos_pools/0","value":{"name":"hijack","base_index":0,"size":1}}"#,
            r#"{"op":"add","path":"/gaudi2/sync/sync_managers/2/sos_pools/0","value":{"name":"insert","base_index":900,"size":8}}"#,
            r#"{"op":"replace","path":"/gaudi2/sync/sync_managers/2/sos_pools/4/size","value":128}"#,
            r#"{"op":"replace","path":"/gaudi2/sync/sync_managers/2/monitors_pools/0","value":{"name":"hijack","base_index":0,"size":1}}"#,
            r#"{"op":"add","path":"/gaudi2/sync/sync_managers/2/monitors_pools/1","value":{"name":"insert","base_index":900,"size":8}}"#,
        ] {
            let patch = compute_net_plus(op);
            for unified in [false, true] {
                let err = validate_session_ownership(
                    SessionPolicy::multi_card_exchange(2, unified),
                    Some(&patch),
                )
                .unwrap_err();
                assert!(
                    matches!(err, OwnershipConflict::DisallowedOverrideOperation { .. }),
                    "expected DisallowedOverrideOperation for {op} (unified={unified}), got {err:?}"
                );
            }
        }
    }
}
