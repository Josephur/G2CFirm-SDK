// SPDX-License-Identifier: MIT OR Apache-2.0
//! Cross-check the independent OpenRattle budget at the public SDK boundary.
use g2cf_exec::runtime::dag::{CommandFootprint, DagCandidate, DagConfig, DagProfile};
#[cfg(test)]
use std::process::Command;

#[derive(Clone, Copy, Debug)]
struct Case {
    data: u64,
    pages: usize,
    windows: usize,
    segment: Option<u64>,
}

// Only public calls determine the answer. An unknown SDK diagnostic is a test
// failure. Do not turn every failure into a single "rejected" value.
fn reference(profile: DagProfile, case: Case) -> String {
    let code = CommandFootprint {
        command_pages: case.pages,
        kernel_windows: case.windows,
    };
    let shared_bytes = match code.shared_bytes() {
        Ok(bytes) => bytes,
        Err(e) => {
            return match e.to_string().as_str() {
                "command size overflow" => "commands".into(),
                "shared command size overflow" => "shared".into(),
                other => panic!("unknown footprint failure {other}"),
            };
        }
    };
    let cfg = DagConfig {
        hbm_bytes: case.data,
        shared_bytes,
    };
    let candidate = DagCandidate {
        config: cfg,
        max_segment_bytes: case.segment,
    };
    match candidate.reservation(profile) {
        Ok(r) => format!(
            "{} {} {} {} {} {} {} {}",
            r.data,
            r.coefficients,
            r.compact,
            r.alignment,
            r.commands,
            r.setup,
            r.need.global_hbm,
            r.need.hbm_shared
        ),
        Err(e) => {
            let message = e.to_string();
            for (prefix, class) in [
                ("invalid HBM data capacity ", "data"),
                ("invalid shared HBM capacity ", "pool"),
                ("compact HBM capacity exceeds aperture", "private"),
                ("invalid HBM segment size cap ", "segment"),
            ] {
                if message.starts_with(prefix) {
                    return class.into();
                }
            }
            panic!("unknown session failure {message}")
        }
    }
}

// Commands, kernel windows, their alignment loss and the rest of the arena.
fn contents(profile: DagProfile, case: Case) -> String {
    let resident = CommandFootprint {
        command_pages: case.pages,
        kernel_windows: case.windows,
    };
    let candidate = DagCandidate {
        config: DagConfig {
            hbm_bytes: case.data,
            shared_bytes: resident.shared_bytes().unwrap(),
        },
        max_segment_bytes: case.segment,
    };
    let b = candidate.breakdown(profile, resident).unwrap();
    let need = b.reservation.need;
    assert!(need.hbm_shared <= b.limits.hbm_shared);
    assert!(need.global_hbm - b.reservation.alignment <= b.limits.global_hbm);
    format!("{} {} {} {}", b.commands, b.code, b.code_alignment, b.spare)
}

const MIB: u64 = 1 << 20;
const MAX: u64 = (1 << 40) - 819_200;
const SMALL: Case = Case {
    data: MIB,
    pages: 0,
    windows: 0,
    segment: None,
};

// Derive a command bound from a valid descriptor list without opening a device.
// Only the output changes, so every product owns a disjoint result span.
fn product_plan() -> Case {
    use g2cf_exec::{
        arena::Arena,
        packets::dag::{Dag, Node, Operation},
    };
    use g2cf_mme_desc::{Gemm, Input};

    let bytes = 128 * MIB;
    let mut hbm = Arena::hbm(0x1001_6000_8000_0000, bytes).unwrap();
    let a = hbm.persistent(64 * 1024 * 2, 128).unwrap();
    let b = hbm.persistent(1024 * 4096 * 2, 128).unwrap();
    let mut nodes = Vec::new();
    for _ in 0..128 {
        let c = hbm.persistent(64 * 4096 * 2, 128).unwrap();
        let op = Gemm::contiguous(
            64,
            1024,
            4096,
            Input::Bf16,
            a.address(),
            b.address(),
            c.address(),
        )
        .unwrap();
        nodes.push(Node {
            op: Operation::Gemm(op),
            after: vec![],
        });
    }
    let pages = Dag::command_pages_upper_bound(&nodes).unwrap();
    assert!(pages > 64);
    assert!(Dag::tiled_window_pages(&nodes, &[], 128).unwrap() <= pages);
    Case {
        data: bytes,
        pages,
        ..SMALL
    }
}

#[cfg_attr(test, test)]
fn descriptor_budget_includes_every_command_page() {
    let case = product_plan();
    let commands = case.pages as u64 * 4096;
    assert_eq!(
        reference(DagProfile::Stock, case),
        format!(
            "{} 819200 0 0 {commands} 8192 {} {}",
            case.data,
            case.data + 819200,
            commands + 8192
        )
    );
}

#[cfg_attr(test, test)]
fn offline_reservations_match_independent_byte_fixtures() {
    use DagProfile::*;
    // All values are in bytes. The segmented reserve applies even if the
    // data happens to fit in a single segment.
    assert_eq!(
        reference(Stock, SMALL),
        "1048576 819200 0 0 262144 8192 1867776 270336"
    );
    assert_eq!(
        reference(
            Compact,
            Case {
                data: 18 * MIB,
                pages: 42,
                windows: 3,
                segment: Some(4 * MIB)
            }
        ),
        "18874368 819200 3145728 4190208 430080 12288 27029504 442368"
    );
    assert_eq!(
        reference(
            StockWide,
            Case {
                pages: 57342,
                ..SMALL
            }
        ),
        "1048576 819200 0 0 234872832 8192 1867776 234881024"
    );
    assert_eq!(
        reference(
            CompactWide,
            Case {
                pages: 57342,
                ..SMALL
            }
        ),
        "pool"
    );
    assert_eq!(
        reference(
            Compact,
            Case {
                data: MAX,
                segment: Some(0),
                ..SMALL
            }
        ),
        "private"
    );
    assert_eq!(
        reference(
            Stock,
            Case {
                data: MAX,
                segment: Some(0),
                ..SMALL
            }
        ),
        "segment"
    );
    assert_eq!(
        reference(
            Stock,
            Case {
                data: 0,
                pages: 32768,
                segment: Some(0),
                ..SMALL
            }
        ),
        "data"
    );
}

#[cfg_attr(test, test)]
fn the_command_arena_breaks_down_into_recorded_bytes() {
    use DagProfile::*;
    let case = |pages, windows| Case {
        pages,
        windows,
        ..SMALL
    };
    for (profile, case, want) in [
        (Stock, case(0, 0), "0 0 0 262144"),
        (Stock, case(32, 1), "131072 65536 61440 4096"),
        (Compact, case(42, 3), "172032 196608 61440 0"),
        (StockWide, case(57342, 0), "234872832 0 0 0"),
        (CompactWide, case(55710, 101), "228188160 6619136 61440 0"),
    ] {
        assert_eq!(contents(profile, case), want);
    }
}

// Run the same independent byte fixtures when built as a native SDK client.
#[cfg(not(test))]
fn main() {
    descriptor_budget_includes_every_command_page();
    offline_reservations_match_independent_byte_fixtures();
    the_command_arena_breaks_down_into_recorded_bytes();
    println!("SDK reservation fixtures passed");
}

#[cfg(all(test, target_pointer_width = "64"))]
#[test]
#[ignore = "requires the checked OpenRattle reserve executable"]
fn checked_program_matches_the_public_sdk() {
    use DagProfile::*;
    let program =
        std::env::var_os("G2CF_RESERVE").expect("set G2CF_RESERVE to the checked executable");
    assert!(std::path::Path::new(&program).is_absolute());
    let mut count = 0;
    for (name, profile, max_pages) in [
        ("stock", Stock, 32766),
        ("stock-wide", StockWide, 57342),
        ("compact", Compact, 32765),
        ("compact-wide", CompactWide, 57341),
    ] {
        let mut compare = |case: Case| {
            let mut process = Command::new(&program);
            process
                .arg(name)
                .arg(case.data.to_string())
                .arg(case.pages.to_string())
                .arg(case.windows.to_string());
            if let Some(cap) = case.segment {
                process.arg(cap.to_string());
            }
            let output = process.output().expect("run reserve");
            assert!(
                output.status.success(),
                "{name} {case:?}: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            let mut expected = reference(profile, case);
            // Totals only. A refusal is a single word.
            if expected.contains(' ') {
                expected = format!("{expected} {}", contents(profile, case));
            }
            assert_eq!(
                String::from_utf8(output.stdout).unwrap(),
                format!("{expected}\n"),
                "{name} {case:?}"
            );
            count += 1;
        };
        compare(product_plan());
        for windows in [0, 1, 3, 101] {
            let overhead = if windows == 0 { 0 } else { 16 * windows + 15 };
            let exact = max_pages - overhead;
            for pages in [0, 1, 63, 64, 65, exact - 1, exact, exact + 1] {
                for segment in [None, Some(4 * MIB)] {
                    compare(Case {
                        data: 18 * MIB,
                        pages,
                        windows,
                        segment,
                    });
                }
            }
        }
        for data in [
            0,
            MIB - 4096,
            MIB,
            MIB + 1,
            MAX - 3 * MIB,
            MAX - 3 * MIB + 4096,
            MAX,
            MAX + 4096,
            u64::MAX,
        ] {
            for segment in [None, Some(0), Some(MIB + 1), Some(MAX), Some(u64::MAX)] {
                compare(Case {
                    data,
                    segment,
                    ..SMALL
                });
            }
        }
        for (pages, windows) in [
            (usize::MAX, usize::MAX),
            (usize::MAX / 4096, 0),
            (usize::MAX / 4096, 1),
            (usize::MAX / 4096 + 1, 0),
            (0, usize::MAX / 65536),
            (0, usize::MAX / 65536 + 1),
            (1, usize::MAX),
            (max_pages + 1, 1),
        ] {
            compare(Case {
                data: 0,
                pages,
                windows,
                segment: Some(0),
            });
        }
    }
    assert_eq!(count, 472);
    eprintln!("{count} candidate budgets matched, including the first refusal");
    for args in [
        &["unknown", "1048576", "0", "0"][..],
        &["stock", "1048576", "0"],
        &["compact", "1048576", "0", "18446744073709551616"],
        &["stock", "1048576", "0", "1", "1048576", "extra"],
    ] {
        let out = Command::new(&program).args(args).output().unwrap();
        assert!(!out.status.success() && out.stdout.is_empty(), "{args:?}");
    }
}
