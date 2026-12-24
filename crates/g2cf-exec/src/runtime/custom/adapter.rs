// SPDX-License-Identifier: MIT OR Apache-2.0
//! A stock-scheduler DAG with independently authenticated NIC slots.
use crate::{
    firmware::{Base, Deployment, Image, Layout, MmeImage, Overrides, Role, Source},
    runtime::{
        Device, Images, Result, check_libraries,
        collective::live_inventory,
        control::Mapping,
        dag::{DagCandidate, DagConfig, DagSession, PoolFree, StockCommandPlan},
        topology::{ArcStatus, ZeroNicKinds},
    },
};

/// A live physical NIC and the release identity selected for its cluster.
/// The status is the standard SCAL report. Both private samples start at the
/// declared DCCM control offset. They are volatile reads, not atomic snapshots.
/// The owner must interpret the role-specific fields and reject torn state.
#[derive(Clone, Debug)]
pub struct NicBinding<'a> {
    pub image: &'a Image,
    pub status: &'a ArcStatus,
    /// Declared prefix, starting with the checked magic and version.
    pub first: Vec<u32>,
    /// Same prefix after all selected private heartbeats have advanced.
    pub second: Vec<u32>,
}

struct Selected<'a> {
    image: &'a Image,
    status: &'a ArcStatus,
}

const NICS: [(Role, &str); 2] = [
    (Role::NicScaleUp, "nic_scaleup"),
    (Role::NicScaleOut, "nic_scaleout"),
];

fn profile(layout: Layout, files: &[Image]) -> Result<Option<MmeImage>> {
    if layout != Layout::FullSram || files.len() != Role::ALL.len() {
        return Err("DAG deployment requires a complete full-SRAM plan".into());
    }
    let mut mme = None;
    for (file, expected) in files.iter().zip(Role::ALL) {
        if file.role() != expected {
            return Err("inconsistent role order".into());
        }
        match (expected, file.source()) {
            (_, Source::Stock) => (),
            (Role::NicScaleUp | Role::NicScaleOut, Source::External(_))
                if file.nic_discovery().is_some() => {}
            (Role::Mme, Source::G2cf) => {
                for version in [MmeImage::Compact, MmeImage::Reports, MmeImage::SramB] {
                    if *file == Overrides::new(Base::G2cfDag(version)).image(Role::Mme)? {
                        mme = Some(version);
                        break;
                    }
                }
                if mme.is_none() {
                    return Err("unsupported DAG MME release".into());
                }
            }
            _ => return Err(format!("incompatible DAG image for {}", expected.key()).into()),
        }
    }
    Ok(mme)
}

// Only a resolved external NIC can carry a private ID declaration.
fn zero_nic_kinds(files: &[Image]) -> ZeroNicKinds {
    let declared = |role: Role| files[role as usize].zero_kind_arc_word().is_some();
    ZeroNicKinds {
        scale_up: declared(Role::NicScaleUp),
        scale_out: declared(Role::NicScaleOut),
    }
}

// Device::open calls this only with a validated, stable SCAL inventory.
// Check coverage for every requested cluster before the first callback.
fn bind<'a>(files: &'a [Image], live: &'a [ArcStatus]) -> Result<Vec<Selected<'a>>> {
    let mut out = Vec::new();
    let mut assigned = [false; 24];
    for (role, cluster) in NICS {
        let image = &files[role as usize];
        if !matches!(image.source(), Source::External(_)) {
            continue;
        }
        let start = out.len();
        for status in live.iter().filter(|s| s.cluster == cluster) {
            if !(45..=68).contains(&status.core.id()) || status.rank as usize != out.len() - start {
                return Err("invalid NIC assignment in SCAL inventory".into());
            }
            if std::mem::replace(&mut assigned[(status.core.id() - 45) as usize], true) {
                return Err("duplicate NIC core in SCAL inventory".into());
            }
            out.push(Selected { image, status });
        }
        if out.len() == start {
            return Err(format!("external slot {} has no active cores", role.key()).into());
        }
    }
    Ok(out)
}

fn observe<'a>(
    selected: &[Selected<'a>],
    mut read: impl FnMut(&Selected<'_>) -> Result<Vec<u32>>,
    mut interval: impl FnMut() -> bool,
) -> Result<Vec<NicBinding<'a>>> {
    if selected.is_empty() {
        return Ok(Vec::new());
    }
    let mut sample = |entry: &Selected<'_>| -> Result<Vec<u32>> {
        let Source::External(abi) = entry.image.source() else {
            return Err("unowned NIC discovery".into());
        };
        let fields = entry.image.nic_discovery().ok_or("undeclared NIC prefix")?;
        let words = read(entry)?;
        if words.len() != fields.words as usize
            || words[..2] != [abi.magic, abi.version]
            || (entry.image.guarded_tag().is_none() && words[2] != abi.caps)
            || entry.image.zero_kind_arc_word().is_some_and(|index| {
                entry.status.kind != 0 || words.get(index as usize) != Some(&entry.status.core.id())
            })
        {
            return Err(format!("NIC identity mismatch on ARC {}", entry.status.core.id()).into());
        }
        Ok(words)
    };
    let first = selected
        .iter()
        .map(&mut sample)
        .collect::<Result<Vec<_>>>()?;
    while interval() {
        let second = selected
            .iter()
            .map(&mut sample)
            .collect::<Result<Vec<_>>>()?;
        if selected.iter().enumerate().all(|(i, entry)| {
            entry.image.nic_discovery().is_some_and(|d| {
                let h = d.heartbeat_word as usize;
                first[i][h] != second[i][h]
            })
        }) {
            return Ok(selected
                .iter()
                .zip(first)
                .zip(second)
                .map(|((entry, first), second)| NicBinding {
                    image: entry.image,
                    status: entry.status,
                    first,
                    second,
                })
                .collect());
        }
    }
    Err("missing private NIC heartbeat progress".into())
}

pub(in crate::runtime) struct TrustedDag<'a> {
    deployment: &'a Deployment<'a>,
    mme: Option<MmeImage>,
    confirm: &'a dyn Fn(NicBinding<'_>) -> Result<()>,
}

impl TrustedDag<'_> {
    pub(in crate::runtime) fn scheduler_path(&self) -> std::path::PathBuf {
        self.deployment
            .images()
            .join(self.deployment.plan().image(Role::Compute).filename())
    }

    pub(in crate::runtime) fn mme(&self) -> Option<MmeImage> {
        self.mme
    }

    pub(in crate::runtime) fn wide_shared(&self) -> bool {
        self.deployment.plan().wide_shared()
    }

    pub(in crate::runtime) fn check(&self) -> Result<()> {
        let p = self.deployment.plan();
        if profile(p.layout(), p.files())? != self.mme {
            return Err("DAG selection changed".into());
        }
        self.deployment.check_active()?;
        Ok(())
    }

    pub(in crate::runtime) fn confirm(&self, dev: &Device) -> Result<()> {
        let files = self.deployment.plan().files();
        let inventory = live_inventory(dev, zero_nic_kinds(files))?;
        let selected = bind(files, &inventory)?;
        let start = std::time::Instant::now();
        let bindings = observe(
            &selected,
            |entry| Mapping::nic_prefix(dev, entry.status.core, entry.image),
            || {
                std::thread::sleep(std::time::Duration::from_millis(2));
                start.elapsed() < std::time::Duration::from_secs(3)
            },
        )?;
        for entry in bindings {
            (self.confirm)(entry)?;
        }
        Ok(())
    }
}

/// Check the complete full-SRAM deployment and libraries without opening a
/// device. Returns the exact MME variant, or `None` for stock. This cannot
/// establish which NIC ports are present or validate their private controls.
/// See [crate::runtime::install_signal_restore_hook] before loading SCAL.
pub fn dag_preflight(deployment: &Deployment<'_>) -> Result<Option<MmeImage>> {
    let p = deployment.plan();
    let mme = profile(p.layout(), p.files())?;
    deployment.check_active()?;
    check_libraries()?;
    Ok(mme)
}

/// Acquire an ordinary stock-scheduler DAG with a verified full-SRAM plan.
/// The MME may be stock, Compact, Reports or SRAM B. Only the two NIC slots
/// may be external. An arena above 128 MiB needs a plan from
/// [Overrides::set_wide_shared]. `None` for `max_segment_bytes` uses normal allocation
/// with automatic fallback. `Some` uses the checked segmented allocator.
///
/// All SCAL bindings and heartbeat progress are checked after boot. Before
/// any DAG allocation or transfer, `confirm` must accept each external NIC
/// in cluster then SCAL rank order. An absent external cluster fails
/// admission. With both NIC slots stock there are no private reads or
/// callbacks. Both samples must match the declared magic and version at
/// words 0 and 1. Standard tags also require exact caps at word 2. For an
/// explicitly guarded version tag the owner interprets the remaining words.
/// Declare the entire discovery prefix and heartbeat with
/// [crate::firmware::External::with_nic_discovery]. The adapter samples
/// for up to three seconds to permit slow private heartbeats.
/// [crate::firmware::External::with_zero_nic_kind] requires a zero common
/// type and the exact physical ARC ID in every private sample for that slot.
///
/// SCAL can replace shutdown and SIGPIPE handlers even on failed opens.
/// Register [crate::runtime::install_signal_restore_hook] before preflight
/// to restore the application policy before `confirm` and during cleanup.
///
/// # Safety
///
/// The caller must authenticate and audit every external image before
/// launch. It must preserve SCAL boot, status and shutdown, and remain
/// independent of the compute scheduler, queues, sync pools and mappings.
/// Every declared word must be readable without side effects. NICs must
/// remain idle or have a separate lifecycle managed out of band. This
/// adapter exposes neither the exclusive compute handle nor a teardown hook.
/// The callback must perform read-only validation of the live private ABI,
/// identity, heartbeat and fault state of the specified core. No work may
/// be left outstanding, including on failure or unwind. The caller owns the
/// NIC protocol and must stop and retire all of its work before the session
/// drops. Use an exclusive card lease and a fresh process. Protect the
/// deployment, stock tree, environment and loader throughout the session.
pub unsafe fn open_dag(
    deployment: &Deployment<'_>,
    config: DagConfig,
    max_segment_bytes: Option<u64>,
    confirm: impl Fn(NicBinding<'_>) -> Result<()>,
) -> Result<DagSession> {
    let p = deployment.plan();
    let trusted = TrustedDag {
        deployment,
        mme: profile(p.layout(), p.files())?,
        confirm: &confirm,
    };
    let images = Images::CustomDag(&trusted);
    match max_segment_bytes {
        Some(limit) => DagSession::open_segmented_inner(config, limit, images),
        None => DagSession::open_inner(config, None, images),
    }
}

/// Like [open_dag], sized by the first candidate that fits the measured free
/// pools as in [DagSession::open_choosing]. The limits of the selected MME
/// image apply to every candidate. `confirm` runs before the choice.
///
/// # Safety
/// All firmware, ownership, discovery and retirement requirements of
/// [open_dag] apply.
pub unsafe fn open_dag_choosing(
    deployment: &Deployment<'_>,
    candidates: &[DagCandidate],
    confirm: impl Fn(NicBinding<'_>) -> Result<()>,
) -> Result<(DagSession, usize, PoolFree)> {
    let p = deployment.plan();
    let trusted = TrustedDag {
        deployment,
        mme: profile(p.layout(), p.files())?,
        confirm: &confirm,
    };
    DagSession::open_choosing_inner(candidates, Images::CustomDag(&trusted))
}

/// Like [open_dag] with a stock MME, caller-selected NICs and automatic
/// command sizing as in [DagSession::open_planned]. Order full plans by
/// increasing shared size. Check [DagSession::shared_bytes] on success.
///
/// # Safety
/// All firmware, ownership, discovery and retirement requirements of
/// [open_dag] apply. The caller must confirm the selected NICs, keep the
/// deployment protected and retire NIC work before the session drops.
pub unsafe fn open_stock_dag_planned(
    deployment: &Deployment<'_>,
    hbm_bytes: u64,
    plans: &[StockCommandPlan],
    confirm: impl Fn(NicBinding<'_>) -> Result<()>,
) -> Result<DagSession> {
    let p = deployment.plan();
    let trusted = TrustedDag {
        deployment,
        mme: profile(p.layout(), p.files())?,
        confirm: &confirm,
    };
    DagSession::open_planned_inner(hbm_bytes, plans, Images::CustomDag(&trusted))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::firmware::{Abi, Choice, External, GuardedTag};
    use g2cf_proto::topology::ArcCore;

    fn files(base: Base) -> Vec<Image> {
        let baseline = Overrides::new(base);
        Role::ALL.map(|role| baseline.image(role).unwrap()).to_vec()
    }

    fn external(role: Role, guarded: bool) -> Image {
        nic_image(role, guarded, false)
    }

    fn nic_image(role: Role, guarded: bool, zero: bool) -> Image {
        let mut o = Overrides::default();
        let abi = Abi {
            magic: 0x31544e49,
            version: 2,
            caps: 0,
            control_offset: 0x3000,
        };
        let mut e = External::new("test_external.bin", [5; 32], abi).unwrap();
        if guarded {
            e = e
                .with_guarded_tag(GuardedTag {
                    offset: 0x160,
                    marker: 123,
                })
                .unwrap();
        }
        if matches!(role, Role::NicScaleUp | Role::NicScaleOut) {
            e = e
                .with_nic_discovery(crate::firmware::NicDiscovery {
                    words: 8,
                    heartbeat_word: 3,
                })
                .unwrap();
        }
        if zero {
            e = e.with_zero_nic_kind(7).unwrap();
        }
        o.set(role, Choice::External(e)).unwrap();
        o.image(role).unwrap()
    }

    #[test]
    fn only_the_selected_mme_and_explicit_nics_can_change() {
        use Layout::FullSram;
        for version in [
            None,
            Some(MmeImage::Compact),
            Some(MmeImage::Reports),
            Some(MmeImage::SramB),
        ] {
            let f = files(version.map_or(Base::Stock, Base::G2cfDag));
            assert_eq!(profile(FullSram, &f).unwrap(), version);
            for layout in [Layout::PrivateSync, Layout::Stock] {
                assert!(profile(layout, &f).is_err());
            }
            for role in Role::ALL {
                for guarded in [false, true] {
                    let mut changed = f.clone();
                    changed[role as usize] = external(role, guarded);
                    let result = profile(FullSram, &changed);
                    if matches!(role, Role::NicScaleUp | Role::NicScaleOut) {
                        assert_eq!(result.unwrap(), version);
                    } else {
                        assert!(result.is_err());
                    }
                }
            }
        }
        for base in [Base::G2cfCompute, Base::G2cfLocal, Base::G2cfStockNic] {
            assert!(profile(FullSram, &files(base)).is_err());
        }
        let mut bad = files(Base::Stock);
        assert!(profile(FullSram, &bad[1..]).is_err());
        bad.swap(0, 1);
        assert!(profile(FullSram, &bad).is_err());
    }

    #[test]
    fn each_selected_nic_cluster_must_have_real_ranks() {
        let mut f = files(Base::G2cfDag(MmeImage::Reports));
        let slot = |id, cluster, rank| ArcStatus {
            core: ArcCore::new(id).unwrap(),
            cluster,
            rank,
            canary: 0x10000,
            heartbeat: 2,
            kind: 0,
            assertion: 0,
            exception: 0,
        };
        let mut live = [
            slot(31, "mme", 0),
            slot(45, "nic_scaleup", 0),
            slot(51, "nic_scaleout", 0),
            slot(52, "nic_scaleup", 1),
        ];
        assert!(bind(&f, &live).unwrap().is_empty());
        for (role, _) in NICS {
            f[role as usize] = external(role, role == Role::NicScaleUp);
        }
        let assignment: Vec<_> = bind(&f, &live)
            .unwrap()
            .into_iter()
            .map(|v| (v.image.role(), v.status.core.id()))
            .collect();
        assert_eq!(
            assignment,
            [
                (Role::NicScaleUp, 45),
                (Role::NicScaleUp, 52),
                (Role::NicScaleOut, 51)
            ]
        );
        assert!(bind(&f, &live[..2]).is_err());
        live[3].rank = 2;
        assert!(bind(&f, &live).is_err());
        live[3] = slot(51, "nic_scaleup", 1);
        assert!(bind(&f, &live).is_err());
        live[3] = slot(33, "nic_scaleup", 1);
        assert!(bind(&f, &live).is_err());
    }

    #[test]
    fn zero_type_binds_every_sample_to_the_selected_physical_core() {
        for (role, cluster) in NICS {
            let mut f = files(Base::G2cfDag(MmeImage::Reports));
            f[role as usize] = nic_image(role, true, true);
            let zero = zero_nic_kinds(&f);
            assert_eq!(zero.scale_up, role == Role::NicScaleUp);
            assert_eq!(zero.scale_out, role == Role::NicScaleOut);
            let live = [45, 68].map(|id| ArcStatus {
                core: ArcCore::new(id).unwrap(),
                cluster,
                rank: u32::from(id == 68),
                canary: 0x10000,
                heartbeat: 2,
                kind: 0,
                assertion: 0,
                exception: 0,
            });
            let run = |live: &[ArcStatus], swap_at: Option<usize>| {
                let entries = bind(&f, live).unwrap();
                let mut n = 0;
                observe(
                    &entries,
                    |entry| {
                        let mut id = entry.status.core.id();
                        if swap_at == Some(n) {
                            id = if id == 45 { 68 } else { 45 };
                        }
                        let heartbeat = u32::from(n >= 4);
                        n += 1;
                        Ok(vec![0x31544e49, 2, 9, heartbeat, 0, 0, 0, id])
                    },
                    || true,
                )
                .map(|bindings| bindings.len())
            };
            assert_eq!(run(&live, None).unwrap(), 2);
            // Initial, stalled and advancing heartbeat samples all bind the ID.
            for at in 0..6 {
                assert!(run(&live, Some(at)).is_err());
            }
            let mut bad = live;
            bad[1].kind = 7;
            assert!(run(&bad, None).is_err());
        }
    }

    #[test]
    fn two_identity_checks_per_active_external_rank_only() {
        assert!(
            observe(&[], |_| panic!("stock read"), || panic!("stock pause"))
                .unwrap()
                .is_empty()
        );
        let mut f = files(Base::G2cfDag(MmeImage::Reports));
        let live = NICS.map(|(role, cluster)| {
            let guarded = role == Role::NicScaleUp;
            f[role as usize] = external(role, guarded);
            ArcStatus {
                core: ArcCore::new(if guarded { 46 } else { 68 }).unwrap(),
                cluster,
                rank: 0,
                canary: 0x10000,
                heartbeat: 4,
                kind: 0,
                assertion: 0,
                exception: 0,
            }
        });
        let entries = bind(&f, &live).unwrap();
        let run = |flip: Option<(usize, usize)>| {
            let calls = std::cell::Cell::new(0);
            observe(
                &entries,
                |entry| {
                    let i = calls.get();
                    calls.set(i + 1);
                    assert_eq!(entry.status.core, live[i % 2].core);
                    let mut words = vec![
                        0x31544e49,
                        2,
                        if i.is_multiple_of(2) { 9 } else { 0 },
                        i as u32,
                        0,
                        0,
                        0,
                        0,
                    ];
                    if let Some((_, index)) = flip.filter(|(sample, _)| *sample == i) {
                        words[index] ^= 1;
                    }
                    Ok(words)
                },
                || {
                    assert_eq!(calls.get(), 2);
                    true
                },
            )
        };
        let data = run(None).unwrap();
        assert_eq!(data.len(), 2);
        assert_eq!(data[0].first[2..4], [9, 0]);
        assert_eq!(data[0].second[2..4], [9, 2]);
        assert_eq!(data[1].second[2..4], [0, 3]);
        for i in 0..4 {
            for field in 0..2 {
                assert!(run(Some((i, field))).is_err());
            }
            assert_eq!(run(Some((i, 2))).is_err(), i % 2 == 1);
        }
        assert!(observe(&entries, |_| Err("read failed".into()), || unreachable!()).is_err());
        let steady = || vec![0x31544e49, 2, 0, 0, 0, 0, 0, 0];
        assert!(observe(&entries, |_| Ok(vec![0; 7]), || unreachable!()).is_err());
        let mut attempts = 0;
        assert!(
            observe(
                &entries,
                |_| Ok(steady()),
                || {
                    attempts += 1;
                    attempts < 4
                }
            )
            .is_err()
        );
        assert_eq!(attempts, 4);
        let mut reads = 0;
        let samples = observe(
            &entries,
            |entry| {
                let mut words = steady();
                // The first rank wraps early, the second advances two samples later.
                if entry.status.rank == 0 && entry.status.core.id() == 46 {
                    words[3] = if reads == 0 { u32::MAX } else { 0 };
                } else if reads >= 7 {
                    words[3] = 1;
                }
                reads += 1;
                Ok(words)
            },
            || true,
        )
        .unwrap();
        assert_eq!(reads, 8);
        assert_eq!(samples[0].first[3], u32::MAX);
        assert_eq!(samples[0].second[3], 0);
        assert_eq!(samples[1].second[3], 1);
    }
}
