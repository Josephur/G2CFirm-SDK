// SPDX-License-Identifier: MIT OR Apache-2.0
use super::*;
use g2cf_proto::crypto::sha256;
use std::collections::BTreeSet;

const ABI: Abi = Abi {
    magic: 0x31435058,
    version: 1,
    caps: 1,
    control_offset: 0x3000,
};

// Independent LE fixture. Only the container, vectors and identity are
// meaningful. There are no executable instructions in this payload.
pub(super) fn wrapper(scheduler: bool) -> Vec<u8> {
    let (uuid, dccm) = if scheduler {
        ([0x326a7af9, 0x68b04180, 0xa7e6fa9c, 0xa83a9e05], 0x10000)
    } else {
        ([0x8535bf20, 0x8e5640a3, 0xa4eaa098, 0x2c1b6df2], 0x8000)
    };
    let hbm = dccm + 44;
    let mut raw = vec![0u8; hbm + 0x40000];
    let words = [26, 2, 0, 0x40000, hbm as u32, dccm as u32, 44];
    for (i, w) in uuid.into_iter().chain(words).enumerate() {
        raw[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
    }
    raw.copy_within(..44, hbm + 0x38000);
    raw[hbm..hbm + 8].copy_from_slice(&[0, 1, 0, 0x40, 16, 1, 0, 0x40]);
    raw[hbm + 128..hbm + 144].copy_from_slice(&[
        0x58, 0x50, 0x43, 0x31, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0x30, 0, 0,
    ]);
    raw
}

fn choice(name: &str, sha: [u8; 32]) -> Choice {
    Choice::External(External::new(name, sha, ABI).unwrap())
}

#[test]
fn ordered_roles_preserve_nics_and_group_slots() {
    let mut seen = BTreeSet::new();
    for (i, role) in Role::ALL.into_iter().enumerate() {
        assert_eq!(role as usize, i);
        assert_eq!(role.key().parse::<Role>().unwrap(), role);
        assert!(seen.insert(role.pointer()));
    }
    assert!("scheduler".parse::<Role>().is_err());
    for (role, pointer) in [
        (Role::GarbageReduction, "schedulers/3"),
        (Role::ScaleUpRecv, "schedulers/4"),
        (Role::EdmaNicPm, "engine_clusters/3"),
        (Role::EdmaNicSm, "engine_clusters/3/engines/1"),
        (Role::EdmaNicSlave, "engine_clusters/3/engines/2"),
    ] {
        assert_eq!(
            role.pointer(),
            format!("/gaudi2/cores/{pointer}/binary_name")
        );
    }
    for (base, count) in [
        (Base::Stock, 0),
        (Base::G2cfCompute, 4),
        (Base::G2cfLocal, 7),
        (Base::G2cfStockNic, 15),
    ] {
        let mut site = Overrides::new(base);
        let files = site.resolve().unwrap();
        assert_eq!(
            files.iter().filter(|f| f.source() == Source::G2cf).count(),
            count
        );
        assert_eq!(
            site.layout(),
            if count == 0 {
                Layout::Stock
            } else {
                Layout::FullSram
            }
        );
        for f in files {
            assert_eq!(digest(&f.sha256_hex()).unwrap(), f.sha256());
        }
        for role in [Role::NicScaleUp, Role::NicScaleOut] {
            assert!(matches!(
                site.set(role, Choice::G2cf),
                Err(Error::Unavailable(_))
            ));
            assert_eq!(site.image(role).unwrap().source(), Source::Stock);
        }
    }
}

#[test]
fn layered_overrides_are_independent_and_reversible() {
    let mut site = Overrides::new(Base::G2cfStockNic);
    site.set(Role::EdmaNicSm, choice("site_sm.bin", [1; 32]))
        .unwrap();
    let mut request = site.layer();
    let before = site.resolve().unwrap();
    request
        .set(Role::EdmaNicSm, choice("other_sm.bin", [2; 32]))
        .unwrap();
    for r in Role::ALL {
        assert_eq!(
            request.image(r).unwrap() != site.image(r).unwrap(),
            r == Role::EdmaNicSm
        );
    }
    request.set(Role::EdmaNicSm, Choice::Stock).unwrap();
    assert_eq!(
        request.image(Role::EdmaNicSm).unwrap().source(),
        Source::Stock
    );
    request.set(Role::EdmaNicSm, Choice::Inherit).unwrap();
    request.set_layout(Layout::PrivateSync);
    request.set_wide_shared(true);
    site.set(Role::EdmaNicSm, Choice::G2cf).unwrap();
    assert_eq!(request.resolve().unwrap(), before);
    assert_eq!(site.layout(), Layout::FullSram);
    assert!(!site.wide_shared() && request.layer().wide_shared());
}

#[test]
fn preview_bases_require_the_right_pins_and_do_not_fall_back() {
    let local = Overrides::new(Base::G2cfLocal);
    let mut wide = Overrides::new(Base::G2cfStockNic);
    let before = wide.resolve().unwrap();
    for (r, staging_pin) in [
        (
            Role::EdmaNicPm,
            "8bcf38c2223422bbf4b974defe84c50cb3cea5982fa4a85de3950f838d2bd070",
        ),
        (
            Role::EdmaNicSm,
            "90911429e358614f56bbb29f7f5865eecf714004c5dd9f476bf051feec53a7d0",
        ),
        (
            Role::EdmaNicSlave,
            "4472d02f45ba322df0d1cc098861ee95e892a5108061a04f61072ea267f94867",
        ),
    ] {
        let stock = local.image(r).unwrap();
        assert_eq!(stock.source(), Source::Stock);
        assert_eq!(wide.image(r).unwrap().source(), Source::G2cf);
        for stale in [stock.sha256(), digest(staging_pin).unwrap()] {
            assert!(matches!(
                wide.set_if(&[(r, stale, Choice::Stock)]),
                Err(Error::Condition(failed)) if failed == r
            ));
        }
    }
    assert_eq!(wide.resolve().unwrap(), before);

    for site in [local, wide] {
        let mut child = site.layer();
        child
            .set(Role::PdmaTx, choice("my_tx.bin", [9; 32]))
            .unwrap();
        for r in Role::ALL {
            assert_eq!(
                child.image(r).unwrap() != site.image(r).unwrap(),
                r == Role::PdmaTx
            );
        }
        assert!(matches!(
            child.verify(|_, _| Err(io::ErrorKind::NotFound.into())),
            Err(Error::Read(Role::Compute, _))
        ));
        let bad = wrapper(true);
        assert!(matches!(
            child.verify(|_, _| Ok(bad.clone())),
            Err(Error::Digest(Role::Compute))
        ));
    }
}

#[test]
fn coupled_changes_are_checked_against_one_snapshot() {
    let mut o = Overrides::new(Base::G2cfLocal);
    let snapshot = o.resolve().unwrap();
    let (a, b) = (Role::Compute, Role::Tpc);
    let pin = |role| snapshot[role as usize].sha256();
    let first = (a, pin(a), choice("new_sched.bin", [1; 32]));
    let second = (b, pin(b), choice("new_tpc.bin", [2; 32]));
    for bad in [
        (b, [4; 32], Choice::Stock),
        first.clone(),
        (b, pin(b), choice("new_sched.bin", [2; 32])),
        (
            b,
            pin(b),
            Choice::External(
                External::new(
                    "bad.bin",
                    [3; 32],
                    Abi {
                        control_offset: 0x8000,
                        ..ABI
                    },
                )
                .unwrap(),
            ),
        ),
    ] {
        assert!(o.set_if(&[first.clone(), bad]).is_err());
        assert_eq!(o.resolve().unwrap(), snapshot);
    }
    o.set_if(&[first, second]).unwrap();
    assert_eq!(o.image(a).unwrap().filename(), "new_sched.bin");
    assert_eq!(o.image(b).unwrap().filename(), "new_tpc.bin");
}

#[test]
fn filenames_and_pins_have_unique_portable_forms() {
    for name in [
        "",
        ".bin",
        "tpc",
        "Tpc.bin",
        "tpc.BIN",
        "../t.bin",
        "m\\t.bin",
        "a.b.bin",
        "a:b.bin",
        "a\"b.bin",
        "tπ.bin",
        "1t.bin",
        "con.bin",
        "com1.bin",
        "lpt9.bin",
        "nul.bin",
        "eng_tpc_cmpt.bin",
        "eng_g2cf_edma_nic_slave.bin",
        &format!("{}.bin", "x".repeat(61)),
    ] {
        assert!(
            matches!(External::new(name, [1; 32], ABI), Err(Error::Filename)),
            "{name}"
        );
    }
    assert!(External::new("ok_1-ok.bin", [0; 32], ABI).is_err());
    assert!(External::new(&format!("{}.bin", "x".repeat(60)), [1; 32], ABI).is_ok());
    for bad in [
        "0".repeat(64),
        "a".repeat(63),
        "a".repeat(65),
        "π".repeat(32),
        "g".repeat(64),
    ] {
        assert!(digest(&bad).is_err());
    }
    assert_eq!(digest(&"Ab".repeat(32)).unwrap(), [0xab; 32]);
}

#[test]
fn control_prefix_must_fit_the_exposed_bank() {
    for (i, role) in Role::ALL.into_iter().enumerate() {
        let first = if i < 6 { 0x59c } else { 0x424 };
        let end = if [0, 1, 2, 4].contains(&i) {
            0x10000
        } else {
            0x8000
        };
        assert_eq!(role.control_limit(), end);
        for offset in [first, end - 32] {
            Abi {
                control_offset: offset,
                ..ABI
            }
            .check(role)
            .unwrap();
        }
        for offset in [first - 4, first + 1, end - 28, u32::MAX] {
            assert!(
                Abi {
                    control_offset: offset,
                    ..ABI
                }
                .check(role)
                .is_err()
            );
        }
    }
    assert!(Abi { magic: 0, ..ABI }.check(Role::Compute).is_err());
    assert!(Abi { version: 0, ..ABI }.check(Role::Tpc).is_err());
}

#[test]
fn valid_hash_alone_does_not_validate_a_bad_wrapper() {
    let raw = wrapper(false);
    let check = |bytes: &[u8]| {
        Role::Tpc
            .resolve(&choice("new.bin", sha256(bytes)))
            .unwrap()
            .check(bytes)
    };
    const H: usize = 0x802c;
    check(&raw).unwrap();
    let mut corrupt = raw.clone();
    corrupt[H + 888] ^= 1;
    let pinned = Role::Tpc.resolve(&choice("new.bin", sha256(&raw))).unwrap();
    assert!(matches!(pinned.check(&corrupt), Err(Error::Digest(_))));
    assert!(matches!(pinned.check(&[]), Err(Error::Size(_))));
    assert!(matches!(check(&wrapper(true)), Err(Error::Size(_))));
    for off in [0, 16, 20, 24, 28, 32, 36, 40] {
        let mut v = raw.clone();
        v[off] ^= 1;
        v[H + 0x38000 + off] ^= 1;
        assert!(matches!(check(&v), Err(Error::Header(_))));
    }
    for off in [0, 4, 8, 12] {
        let mut v = raw.clone();
        v[H + 128 + off] ^= 1;
        assert!(matches!(check(&v), Err(Error::Abi(_))));
    }
    for (off, word) in [
        (0, 0u32),
        (0, 0x40000004),
        (4, 0x40000101),
        (4, 0x40000080),
        (0, 0x40038000),
        (4, 0x40040000),
    ] {
        let mut v = raw.clone();
        v[H + off..H + off + 4].copy_from_slice(&word.to_le_bytes());
        assert!(matches!(check(&v), Err(Error::Vector(_))));
    }
    let mut v = raw.clone();
    v[H - 1] = 1;
    assert!(matches!(check(&v), Err(Error::Dccm(_))));
    let mut v = raw;
    v[H + 0x38000 + 43] ^= 1;
    assert!(matches!(check(&v), Err(Error::Mirror(_))));
}

#[test]
fn plan_requires_every_file_and_binds_manifest_to_guarded_patch() {
    let payloads = [wrapper(true), wrapper(false)];
    let bytes = |r: Role| &payloads[usize::from((r as u8) >= 6)];
    let pins = payloads.each_ref().map(|b| sha256(b));
    let mut o = Overrides::new(Base::G2cfStockNic);
    for (i, r) in Role::ALL.into_iter().enumerate() {
        o.set(
            r,
            choice(&format!("my_{}.bin", r.key()), pins[usize::from(i >= 6)]),
        )
        .unwrap();
    }
    assert!(matches!(
        o.verify(|r, _| if r == Role::Mme {
            Err(io::ErrorKind::NotFound.into())
        } else {
            Ok(bytes(r).clone())
        }),
        Err(Error::Read(Role::Mme, _))
    ));
    let mut calls = 0;
    let plan = o
        .verify(|r, name| {
            calls += 1;
            assert_eq!(name, format!("my_{}.bin", r.key()));
            Ok(bytes(r).clone())
        })
        .unwrap();
    assert_eq!(calls, 17);
    assert_eq!(plan.files().len(), 17);
    assert_eq!(plan.layout(), Layout::FullSram);
    let patch = plan.patch_json();
    let manifest = plan.manifest_json();
    assert_eq!(patch, plan.patch_json());
    assert_eq!(manifest, plan.manifest_json());
    let hash = sha256(patch.as_bytes())
        .map(|b| format!("{b:02x}"))
        .concat();
    assert!(manifest.contains(&format!(r#""patch_sha256":"{hash}""#)));
    let (tests, edits) = patch.split_once(r#""op":"add""#).unwrap();
    assert!(!tests.contains(r#""op":"replace""#));
    assert!(!edits.contains(r#""op":"test""#));
    for (cluster, queues) in [
        (4, crate::pdma::PDMA_RX_QUEUES),
        (5, crate::pdma::PDMA_TX_QUEUES),
    ] {
        let records = queues
            .iter()
            .map(|q| {
                format!(
                    r#"{{"index":{},"scheduler":{{"dup_trigger":"{}","group":"{}","name":"{}"}}}}"#,
                    q.index, q.dup_trigger, q.group_name, q.scheduler
                )
            })
            .collect::<Vec<_>>()
            .join(",");
        let guard = format!(
            r#"{{"op":"test","path":"/gaudi2/cores/engine_clusters/{cluster}/queues","value":[{records}]}}"#
        );
        for guarded in [
            tests,
            crate::pdma::OVERRIDE_BOTH_JSON,
            if cluster == 4 {
                crate::pdma::OVERRIDE_RX_JSON
            } else {
                crate::pdma::OVERRIDE_TX_JSON
            },
            include_str!("../../collective.json"),
            include_str!("../../stock-nic.json"),
            include_str!("../../stock-network.json"),
        ] {
            assert_eq!(guarded.matches(&guard).count(), 1);
        }
    }
    assert_eq!(edits.matches(r#""op":"replace""#).count(), 18);
    assert!(edits.contains(r#""base_index":512,"size":8"#));
    assert!(edits.contains(r#""base_index":640,"size":24"#));
    for r in Role::ALL {
        assert_eq!(plan.image(r).role(), r);
        assert_eq!(plan.replacement(r).unwrap(), bytes(r));
        assert!(tests.contains(&r.pointer()));
        assert!(edits.contains(&format!(
            r#""path":"{}","value":"my_{}""#,
            r.pointer(),
            r.key()
        )));
        assert!(manifest.contains(&format!("my_{}.bin", r.key())));
    }
}

#[test]
fn a_wide_pool_is_opt_in_and_changes_only_its_guarded_size() {
    let payloads = [wrapper(true), wrapper(false)];
    let pins = payloads.each_ref().map(|b| sha256(b));
    for layout in [Layout::Stock, Layout::PrivateSync, Layout::FullSram] {
        let mut o = Overrides::default();
        for r in Role::ALL {
            let pin = pins[usize::from(r as u8 >= 6)];
            o.set(r, choice(&format!("my_{}.bin", r.key()), pin))
                .unwrap();
        }
        o.set_layout(layout);
        let verify = |o: &Overrides| {
            o.verify(|r, _| Ok(payloads[usize::from(r as u8 >= 6)].clone()))
                .unwrap()
        };
        let plain = verify(&o);
        assert!(!plain.wide_shared());
        o.set_wide_shared(true);
        let wide = verify(&o);
        assert!(wide.wide_shared());
        let ops = |p: &Plan| -> Vec<String> {
            p.patch_json()
                .lines()
                .map(|l| l.trim().trim_end_matches(',').to_owned())
                .collect()
        };
        let (before, after) = (ops(&plain), ops(&wide));
        let added: Vec<_> = after.iter().filter(|op| !before.contains(op)).collect();
        assert_eq!(after.len(), before.len() + 2);
        let [guard, size] = added[..] else {
            panic!("{added:?}")
        };
        // The same two operations as in the fixed DAG overrides.
        for file in [
            include_str!("../../full-sram-wide.json"),
            include_str!("../../stock-sram-wide.json"),
            include_str!("../../mme-sram-wide.json"),
        ] {
            assert!(file.contains(guard.as_str()) && file.contains(size.as_str()));
        }
        // Every guard still precedes the first edit.
        let first_edit = after
            .iter()
            .position(|l| l.contains(r#""op":"add""#) || l.contains(r#""op":"replace""#));
        let last_test = after.iter().rposition(|l| l.contains(r#""op":"test""#));
        assert!(last_test < first_edit);
        assert!(!plain.manifest_json().contains("hbm_shared_mib"));
        assert!(wide.manifest_json().contains(r#""hbm_shared_mib":224"#));
    }
}

#[test]
fn dag_images_are_separate_pins_with_an_identical_name() {
    let mut seen = BTreeSet::new();
    for mme in [MmeImage::Compact, MmeImage::Reports, MmeImage::SramB] {
        let mut o = Overrides::new(Base::G2cfDag(mme));
        assert_eq!(o.layout(), Layout::FullSram);
        for role in Role::ALL {
            let image = o.image(role).unwrap();
            if role == Role::Mme {
                assert_eq!(image.filename(), "eng_g2cf_mme.bin");
                assert!(seen.insert(image.sha256()));
                assert_eq!(image.source(), Source::G2cf);
                o.set(role, Choice::Stock).unwrap();
                assert_eq!(o.image(role).unwrap().source(), Source::Stock);
                o.set(role, Choice::Inherit).unwrap();
                assert_eq!(o.image(role).unwrap(), image);
            } else {
                assert_eq!(image.source(), Source::Stock);
                assert!(o.set(role, Choice::Mme(mme)).is_err());
            }
        }
    }
}

#[test]
fn private_discovery_is_declared_bounded_and_nic_only() {
    let make = |at| {
        External::new(
            "sample.bin",
            [9; 32],
            Abi {
                control_offset: at,
                ..ABI
            },
        )
        .unwrap()
    };
    let discovery = NicDiscovery {
        words: 32,
        heartbeat_word: 31,
    };
    let selected = |at| Choice::External(make(at).with_nic_discovery(discovery).unwrap());
    let limit = Role::NicScaleUp.control_limit();
    for (words, heartbeat_word) in [(0, 0), (7, 5), (33, 7), (u32::MAX, 1), (8, 2), (8, 8)] {
        assert!(
            make(0x600)
                .with_nic_discovery(NicDiscovery {
                    words,
                    heartbeat_word
                })
                .is_err()
        );
    }
    assert!(
        make(0x600)
            .with_nic_discovery(discovery)
            .unwrap()
            .with_nic_discovery(discovery)
            .is_err()
    );
    for role in Role::ALL {
        let image = role.resolve(&selected(limit - 128));
        if matches!(role, Role::NicScaleUp | Role::NicScaleOut) {
            let image = image.unwrap();
            assert_eq!(image.nic_discovery(), Some(discovery));
            assert!(
                image
                    .manifest_entry()
                    .contains(r#""nic_discovery":{"words":32,"heartbeat_word":31}"#)
            );
            assert!(role.resolve(&selected(limit - 124)).is_err());
        } else {
            assert!(image.is_err());
        }
    }
}

#[test]
fn independent_guarded_tags_require_a_specific_version_location_and_digest() {
    const H: usize = 0x802c;
    let tag = GuardedTag {
        offset: 0x240,
        marker: 0xf003_ba55,
    };
    let abi = Abi { caps: 0, ..ABI };
    let declared = |bytes: &[u8]| External::new("my_worker.bin", sha256(bytes), abi).unwrap();
    let mut data = wrapper(false);
    let words = [tag.marker, abi.magic, abi.version, !tag.marker];
    for (i, word) in words.into_iter().enumerate() {
        let at = H + tag.offset as usize + 4 * i;
        data[at..at + 4].copy_from_slice(&word.to_le_bytes());
    }
    let image = |bytes: &[u8]| {
        Role::NicScaleUp
            .resolve(&Choice::External(
                declared(bytes).with_guarded_tag(tag).unwrap(),
            ))
            .unwrap()
    };
    let checked = image(&data);
    checked.check(&data).unwrap();
    assert_eq!(checked.guarded_tag(), Some(tag));
    // Selecting a tag changes the identity width. Declare it before discovery.
    let fields = NicDiscovery {
        words: 16,
        heartbeat_word: 3,
    };
    assert!(matches!(
        declared(&data)
            .with_nic_discovery(fields)
            .unwrap()
            .with_guarded_tag(tag),
        Err(Error::InvalidTag)
    ));
    let legacy = declared(&data).with_guarded_tag(tag).unwrap();
    assert!(legacy.clone().with_zero_nic_kind(7).is_err());
    assert!(
        declared(&data)
            .with_nic_discovery(fields)
            .unwrap()
            .with_zero_nic_kind(7)
            .is_err()
    );
    let prefix = legacy.with_nic_discovery(fields).unwrap();
    for index in [0, 1, 3, 16, u32::MAX] {
        assert!(prefix.clone().with_zero_nic_kind(index).is_err());
    }
    let private = prefix.clone().with_zero_nic_kind(15).unwrap();
    assert!(private.clone().with_zero_nic_kind(7).is_err());
    for role in Role::ALL {
        let resolved = role.resolve(&Choice::External(private.clone()));
        if !matches!(role, Role::NicScaleUp | Role::NicScaleOut) {
            assert!(resolved.is_err());
            continue;
        }
        let image = resolved.unwrap();
        image.check(&data).unwrap();
        let typed = role.resolve(&Choice::External(prefix.clone())).unwrap();
        assert_eq!(typed.zero_kind_arc_word(), None);
        assert_eq!(image.zero_kind_arc_word(), Some(15));
        assert_eq!(typed.sha256(), image.sha256());
        assert_ne!(typed.manifest_entry(), image.manifest_entry());
        assert!(image.manifest_entry().contains(
            r#""nic_discovery":{"words":16,"heartbeat_word":3,"zero_kind_arc_word":15}"#
        ));
    }
    assert!(
        checked
            .manifest_entry()
            .contains(r#""guarded_tag":{"offset":576,"marker":"#)
    );
    for i in 0..16 {
        let mut mutated = data.clone();
        mutated[H + tag.offset as usize + i] ^= 1;
        assert!(matches!(checked.check(&mutated), Err(Error::Digest(_))));
        assert!(matches!(
            image(&mutated).check(&mutated),
            Err(Error::Abi(_))
        ));
    }
    let untagged = Role::NicScaleUp
        .resolve(&Choice::External(declared(&data)))
        .unwrap();
    assert!(matches!(untagged.check(&data), Err(Error::Abi(_))));
    let mut vector = data.clone();
    vector[H..H + 4].copy_from_slice(&(0x4000_0000 + tag.offset).to_le_bytes());
    assert!(matches!(
        image(&vector).check(&vector),
        Err(Error::Vector(_))
    ));
    for offset in [0, 4, 124, 129, 0x37ff4, 0x38028, 0x3fff4, u32::MAX] {
        assert!(
            declared(&data)
                .with_guarded_tag(GuardedTag { offset, ..tag })
                .is_err()
        );
    }
    for marker in [0, u32::MAX] {
        assert!(
            declared(&data)
                .with_guarded_tag(GuardedTag { marker, ..tag })
                .is_err()
        );
    }
    assert!(
        External::new("worker.bin", [5; 32], ABI)
            .unwrap()
            .with_guarded_tag(tag)
            .is_err()
    );
    assert!(
        declared(&data)
            .with_guarded_tag(tag)
            .unwrap()
            .with_guarded_tag(tag)
            .is_err()
    );
}
