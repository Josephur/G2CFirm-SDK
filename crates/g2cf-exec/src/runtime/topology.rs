// SPDX-License-Identifier: MIT OR Apache-2.0
//! Read-only discovery of the active SCAL partition. This opens an
//! exclusively leased device using the pinned stock images and sends no jobs.
use super::{Device, Images, Result, check, control::Mapping, scal};
use g2cf_proto::{arc_engine::EngineType, topology::ArcCore};
use std::ffi::CStr;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArcStatus {
    pub core: ArcCore,
    pub cluster: &'static str,
    pub rank: u32,
    pub canary: u32,
    pub heartbeat: u32,
    pub kind: u32,
    pub assertion: u32,
    pub exception: u32,
}

fn inspect(dev: &Device, h: scal::Handle, group: &'static CStr, rank: u32) -> Result<ArcStatus> {
    if h.is_null() {
        return Err("null SCAL control core".into());
    }
    let mut info = scal::CoreInfo::default();
    // SAFETY: the SCAL owner retains the stream/cluster containing this core.
    check("control core", unsafe {
        (dev.api.scal_control_core_get_info)(h, &mut info)
    })?;
    if info.scal != dev.scal {
        return Err("foreign SCAL core".into());
    }
    let core = ArcCore::new(info.idx).map_err(|_| "invalid control core id")?;
    let [canary, heartbeat, kind, _, assertion, exception] = Mapping::arc_status(dev, core)
        .map_err(|err| format!("status {group:?} rank {rank} ARC {} ({err})", core.id()))?;
    Ok(ArcStatus {
        core,
        cluster: group.to_str()?,
        rank,
        canary,
        heartbeat,
        kind,
        assertion,
        exception,
    })
}
pub(super) const STREAMS: [&CStr; 6] = [
    c"compute0",
    c"scaleout_receive0",
    c"scaleout_send0",
    c"scaleup_receive0",
    c"network_garbage_collector_and_reduction0",
    c"scaleup_send0",
];

pub(super) fn scheduler(dev: &Device, arc: u32) -> Result<ArcStatus> {
    let &name = STREAMS.get(arc as usize).ok_or("invalid scheduler")?;
    // SCAL only populates stream info after set_commands_buffer. Query
    // by physical core ID so this survey does not allocate or bind a CCB.
    let mut h = std::ptr::null_mut();
    // SAFETY: bounded scheduler ID and writable handle, valid for this owner.
    check("scheduler by ID", unsafe {
        (dev.api.scal_get_core_handle_by_id)(dev.scal, arc, &mut h)
    })?;
    let status = inspect(dev, h, name, 0)?;
    if status.core.id() != arc {
        return Err(format!(
            "scheduler {name:?} selected ARC {}, expected {arc}",
            status.core.id()
        )
        .into());
    }
    Ok(status)
}

pub(super) fn engine(dev: &Device, name: &'static CStr, core: ArcCore) -> Result<ArcStatus> {
    let h = dev.find(name, dev.api.scal_get_cluster_handle_by_name)?;
    let mut info = scal::ClusterInfo::default();
    // SAFETY: the cluster handle belongs to this SCAL instance.
    check("single-engine cluster", unsafe {
        (dev.api.scal_cluster_get_info)(h, &mut info)
    })?;
    if info.num_engines != 1 {
        return Err("expected single-engine cluster".into());
    }
    let s = inspect(dev, info.engines[0], name, 0)?;
    if s.core != core || s.canary != 0x10000 || s.assertion | s.exception != 0 {
        return Err(format!("bad engine binding {s:?}").into());
    }
    Ok(s)
}

// Only the custom DAG adapter can declare a private ARC ID in place of
// a NIC's standard type. All other roles always require the standard type.
#[derive(Clone, Copy, Default)]
pub(super) struct ZeroNicKinds {
    pub scale_up: bool,
    pub scale_out: bool,
}

pub(super) fn collect(dev: &Device, zero: ZeroNicKinds) -> Result<Vec<ArcStatus>> {
    let mut out = Vec::with_capacity(68);
    let mut unavailable = false;
    for arc in 0..6 {
        match scheduler(dev, arc) {
            Ok(status) => out.push(status),
            Err(e) => {
                unavailable = true;
                eprintln!("scheduler {arc} unavailable ({e})");
            }
        }
    }
    for name in [
        c"compute_tpc",
        c"mme",
        c"compute_edma",
        c"pdma_rx",
        c"pdma_tx",
        c"rotator",
        c"network_edma_0",
        c"nic_scaleup",
        c"nic_scaleout",
    ] {
        let h = dev.find(name, dev.api.scal_get_cluster_handle_by_name);
        let h = match h {
            Ok(handle) => handle,
            Err(e) if [c"nic_scaleup", c"nic_scaleout"].contains(&name) => {
                eprintln!("unavailable optional cluster {name:?} ({e})");
                continue;
            }
            Err(e) => {
                unavailable = true;
                eprintln!("missing {name:?} ({e})");
                continue;
            }
        };
        let mut info = scal::ClusterInfo::default();
        // SAFETY: output buffer includes all of the engine handle array.
        check("cluster info", unsafe {
            (dev.api.scal_cluster_get_info)(h, &mut info)
        })?;
        let engines = info
            .engines
            .get(..info.num_engines as usize)
            .ok_or("invalid engine count")?;
        for (i, &core) in engines.iter().enumerate() {
            match inspect(dev, core, name, i as u32) {
                Ok(status) => out.push(status),
                Err(e) => {
                    unavailable = true;
                    eprintln!("cannot inspect {name:?} rank {i} ({e})");
                }
            }
        }
    }
    out.sort_unstable_by_key(|s| s.core);
    if unavailable || validate(&out, zero).is_err() {
        for status in &out {
            eprintln!("{status:?}");
        }
        validate(&out, zero)?;
        return Err("one or more expected SCAL cores unavailable".into());
    }
    Ok(out)
}

fn validate(out: &[ArcStatus], zero: ZeroNicKinds) -> Result<()> {
    let mut up = 0;
    let mut down = 0;
    let mut mandatory = 0u64;
    let mut nics = 0u32;
    for status in out {
        let id = status.core.id();
        if id < 45 {
            if mandatory & (1 << id) != 0 {
                return Err("repeated ARC in SCAL topology".into());
            }
            mandatory |= 1 << id;
        } else {
            let bit = 1 << (id - 45);
            if nics & bit != 0 {
                return Err("duplicate NIC port".into());
            }
            nics |= bit;
            match status.cluster {
                "nic_scaleup" => up |= bit,
                "nic_scaleout" => down |= bit,
                _ => return Err("NIC not assigned to a network cluster".into()),
            }
        }
    }
    if mandatory != ((1u64 << 45) - 1) ^ (1 << 30) {
        return Err("incomplete scheduler or engine assignment".into());
    }
    if !g2cf_proto::network::partition_valid(up, down) {
        return Err("invalid NIC partition".into());
    }
    for s in out {
        let id = s.core.id();
        let (cluster, rank) = match id {
            0..=5 => (STREAMS[id as usize].to_str()?, 0),
            6..=29 => ("compute_tpc", id - 6),
            31..=32 => ("mme", id - 31),
            33..=37 => ("compute_edma", id - 33),
            38..=40 => ("network_edma_0", id - 38),
            41 => ("pdma_rx", 0),
            42 => ("pdma_tx", 0),
            43..=44 => ("rotator", id - 43),
            45..=68 => {
                let ports = if s.cluster == "nic_scaleup" { up } else { down };
                (s.cluster, (ports & ((1 << (id - 45)) - 1)).count_ones())
            }
            _ => return Err("unknown physical ARC ID".into()),
        };
        if (s.cluster, s.rank) != (cluster, rank) {
            return Err(format!("bad binding {s:?}, expected {cluster} rank {rank}").into());
        }
        let expected = s.core.scheduler().map(|t| t as u32).or_else(|| {
            s.core.engine(up, down).map(|kind| match kind {
                EngineType::NicScaleUp if zero.scale_up => 0,
                EngineType::NicScaleOut if zero.scale_out => 0,
                _ => kind as u32,
            })
        });
        if s.canary != 0x10000 || s.assertion | s.exception != 0 || expected != Some(s.kind) {
            return Err(format!("unexpected SCAL status {s:?}, expected type {expected:?}").into());
        }
    }
    Ok(())
}

/// Read all enabled roles. No traffic, writes to DCCM, or bare-metal debug mode.
pub fn stock() -> Result<Vec<ArcStatus>> {
    Device::scoped(Images::Stock, |dev| {
        let out = collect(dev, ZeroNicKinds::default())?;
        for name in [c"hbm_binary", c"hbm_shared", c"global_hbm"] {
            let (_, p) = dev.pool_info(name)?;
            println!(
                "{} device={:#x} core={:#x} bytes={:#x}",
                name.to_str()?,
                p.device_base_address,
                p.core_base_address,
                p.total_size
            );
        }
        Ok(out)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn physical_bindings_and_sparse_network() {
        let validate = |live: &[ArcStatus]| super::validate(live, ZeroNicKinds::default());
        let mut live = Vec::new();
        for (group, lo, n) in [
            ("compute0", 0, 1),
            ("scaleout_receive0", 1, 1),
            ("scaleout_send0", 2, 1),
            ("scaleup_receive0", 3, 1),
            ("network_garbage_collector_and_reduction0", 4, 1),
            ("scaleup_send0", 5, 1),
            ("compute_tpc", 6, 24),
            ("mme", 31, 2),
            ("compute_edma", 33, 5),
            ("network_edma_0", 38, 3),
            ("pdma_rx", 41, 1),
            ("pdma_tx", 42, 1),
            ("rotator", 43, 2),
            ("nic_scaleup", 45, 2),
            ("nic_scaleout", 68, 1),
        ] {
            for rank in 0..n {
                let core =
                    ArcCore::new(if lo == 45 && rank == 1 { 60 } else { lo + rank }).unwrap();
                let kind = core
                    .scheduler()
                    .map(|s| s as u32)
                    .or_else(|| core.engine(0x8001, 1 << 23).map(|e| e as u32))
                    .unwrap();
                live.push(ArcStatus {
                    core,
                    cluster: group,
                    rank,
                    canary: 0x10000,
                    kind,
                    heartbeat: 1,
                    assertion: 0,
                    exception: 0,
                });
            }
        }
        assert_eq!((live[3].kind, live[4].kind), (4, 1));
        validate(&live).unwrap();
        for scale_up in [false, true] {
            for scale_out in [false, true] {
                let zero = ZeroNicKinds {
                    scale_up,
                    scale_out,
                };
                let mut mixed = live.clone();
                for s in &mut mixed {
                    if (s.cluster == "nic_scaleup" && scale_up)
                        || (s.cluster == "nic_scaleout" && scale_out)
                    {
                        s.kind = 0;
                    }
                }
                super::validate(&mixed, zero).unwrap();
                assert_eq!(validate(&mixed).is_err(), scale_up || scale_out);
                for i in 0..mixed.len() {
                    for field in 0..5 {
                        let mut bad = mixed.clone();
                        let s = &mut bad[i];
                        match field {
                            0 => s.kind ^= if s.cluster == "nic_scaleout" { 8 } else { 7 },
                            1 => s.canary = 0,
                            2 => s.rank += 1,
                            3 => s.assertion = 1,
                            _ => s.exception = 1,
                        }
                        assert!(super::validate(&bad, zero).is_err());
                    }
                }
            }
        }
        for i in 0..live.len() {
            let mut bad = live.clone();
            bad[i].rank += 1;
            assert!(validate(&bad).is_err());
            bad[i] = live[i].clone();
            bad[i].exception = 1;
            assert!(validate(&bad).is_err());
        }
        live[3].cluster = live[4].cluster;
        assert!(validate(&live).is_err());
        live[3].cluster = "scaleup_receive0";
        validate(&live[..44]).unwrap();
        assert!(validate(&live[..43]).is_err());
        live.truncate(44);
        for rank in 0..24 {
            live.push(ArcStatus {
                core: ArcCore::new(45 + rank).unwrap(),
                rank,
                kind: 7,
                cluster: "nic_scaleup",
                ..live[0].clone()
            });
        }
        assert!(validate(&live[..66]).is_err());
        assert!(validate(&live[..67]).is_err());
        validate(&live).unwrap();
        let zero = ZeroNicKinds {
            scale_up: true,
            scale_out: false,
        };
        assert!(super::validate(&live, zero).is_err());
        for s in &mut live[44..] {
            s.kind = 0;
        }
        super::validate(&live, zero).unwrap();
        assert!(validate(&live).is_err());
        assert!(super::validate(&live[..67], zero).is_err());
    }
}
