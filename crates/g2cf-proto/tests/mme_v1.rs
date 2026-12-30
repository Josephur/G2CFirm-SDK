// SPDX-License-Identifier: MIT OR Apache-2.0
//! Hold the public V1 checks to literal byte fixtures, and compare them with
//! the separately proved OpenRattle program.
mod admission;
use admission::{assert_reached, bytes, counters, hex, random, write};
use g2cf_proto::mme_indirect::*;

const FIXTURES: &str = include_str!("fixtures/mme_v1.txt");

fn config(ctrl: &G2cfMmeCtrlV1) -> String {
    match validate_ctrl_config(ctrl) {
        Ok(None) => "stock".into(),
        Ok(Some(w)) => {
            assert_eq!(w.win_ofs, 0);
            format!(
                "window {} {} {} {}",
                w.win_msb, w.win_lsb, w.table_off, w.table_bytes
            )
        }
        Err(code) => format!("fault {code}"),
    }
}

fn entry(e: &G2cfMmeEntryV1) -> String {
    match validate_entry(e) {
        Ok(()) => "ok".into(),
        Err(code) => format!("fault {code}"),
    }
}

#[test]
fn literal_blocks_decode_and_answer_as_written() {
    let mut seen = [0; 2];
    for line in FIXTURES.lines().filter(|l| !l.starts_with('#')) {
        let f: Vec<&str> = line.split(' ').collect();
        let dec = |at: usize| f[at].parse::<u32>().unwrap();
        let word = |at: usize| u32::from_str_radix(f[at], 16).unwrap();
        let addr = |at: usize| u64::from_str_radix(f[at], 16).unwrap();
        match f[0] {
            "ctrl" => {
                let raw = bytes(f[10]);
                let c = G2cfMmeCtrlV1::from_le_bytes(&raw).unwrap();
                assert_eq!(c.to_le_bytes(), raw[..]);
                let fields = (
                    c.mode,
                    c.flags,
                    c.table_hbm_addr(),
                    c.table_entries,
                    c.router_hbm_off,
                );
                assert_eq!(
                    fields,
                    (dec(1), word(2), addr(3), dec(4), word(5)),
                    "{line}"
                );
                let fields = (
                    c.router_entries,
                    c.wd_seq_start,
                    c.wd_seq_end,
                    c.sync_sob_lbu_addr,
                );
                assert_eq!(fields, (dec(6), dec(7), dec(8), word(9)), "{line}");
                assert_eq!(config(&c), f[11..].join(" "), "{line}");
                seen[0] += 1;
            }
            "entry" => {
                let raw = bytes(f[7]);
                let e = G2cfMmeEntryV1::from_le_bytes(&raw).unwrap();
                assert_eq!(e.to_le_bytes(), raw[..]);
                let fields = (
                    e.flags,
                    e.operand_sel,
                    e.addr_eng0,
                    e.addr_eng1,
                    e.fp8_bias,
                    e.sync_target,
                );
                assert_eq!(
                    fields,
                    (word(1), dec(2), addr(3), addr(4), word(5), dec(6)),
                    "{line}"
                );
                assert_eq!(entry(&e), f[8..].join(" "), "{line}");
                seen[1] += 1;
            }
            other => panic!("unknown fixture {other}"),
        }
    }
    assert_eq!(seen, [35, 14]);
}

// Every combination of the boundary values below, then seeded random blocks
// that mix them with arbitrary words. `mme_mode3.rs` covers mode 3.
fn cases() -> Vec<(String, String)> {
    const FLAGS: [u32; 12] = [0, 7, 8, 15, 16, 24, 31, 32, 64, 0x100, 0x300, 1 << 31];
    const TABLES: [u64; 9] = [
        0,
        0x1001_6000_0000_0000,
        0x1001_6000_0fff_ffe0,
        0x1001_6000_0fe0_0000,
        0x1001_6000_0fe0_0020,
        0x1001_60ff_ffff_ffe0,
        0x1001_6000_1000_0010,
        0x1001_5fff_ffff_ffe0,
        0x1001_6100_0000_0000,
    ];
    const COUNTS: [u32; 5] = [0, 1, 2, 65_536, 65_537];
    const ROUTERS: [u32; 6] = [0, 1, 0x0ffe_0000, 0x0ffe_0002, 0x0fff_fffe, u32::MAX - 1];
    const RANGES: [(u32, u32); 4] = [(0, 0), (4, 4), (4, 5), (u32::MAX, 0)];
    const SYNCS: [u32; 10] = [
        0,
        4,
        0xf40f_fffc,
        0xf410_0000,
        0xf410_7ffc,
        0xf410_8000,
        0xf430_0002,
        0xf450_7ffc,
        0xf470_7ffc,
        0xf490_0000,
    ];
    let mut out = Vec::new();
    let mut push = |c: G2cfMmeCtrlV1| {
        out.push((format!("ctrl {}", hex(&c.to_le_bytes())), config(&c)));
    };
    let make = |mode, flags, table: u64, entries, router, routes, range: (u32, u32), sync| {
        let mut c = G2cfMmeCtrlV1 {
            mode,
            flags,
            table_entries: entries,
            router_hbm_off: router,
            router_entries: routes,
            wd_seq_start: range.0,
            wd_seq_end: range.1,
            sync_sob_lbu_addr: sync,
            ..Default::default()
        };
        c.set_table_hbm_addr(table);
        c
    };
    for mode in [0, 1, 2, 4, u32::MAX] {
        for flags in FLAGS {
            for sync in SYNCS {
                for table in TABLES {
                    push(make(mode, flags, table, 1, 0, 1, (0, 0), sync));
                }
            }
        }
    }
    for mode in [1, 2] {
        for table in TABLES {
            for entries in COUNTS {
                for router in ROUTERS {
                    for routes in COUNTS {
                        for range in RANGES {
                            push(make(mode, 0, table, entries, router, routes, range, 0));
                        }
                    }
                }
            }
        }
    }
    for mode in [0, 1, 2] {
        for sync in counters() {
            push(make(mode, 0, TABLES[1], 1, 0, 1, (0, 0), sync));
        }
        for off in 0..=64 {
            push(make(mode, 0, TABLES[1] + off, 1, 0, 1, (0, 0), 0));
            push(make(mode, 0, TABLES[1], 1, 64 + off as u32, 1, (0, 0), 0));
        }
    }
    let mut next = random();
    for _ in 0..20_000 {
        let r = next();
        let pick = |n: usize, shift: u32| (r >> shift) as usize % n;
        let raw = next();
        let table = if r & 1 == 0 {
            TABLES[pick(9, 1)]
        } else {
            0x1001_6000_0000_0000 | (raw & 0xff_ffff_ffe0)
        };
        let entries = if r & 2 == 0 {
            COUNTS[pick(5, 2)]
        } else {
            (raw >> 40) as u32 % 70_000
        };
        let router = if r & 4 == 0 {
            ROUTERS[pick(6, 3)]
        } else {
            (raw >> 7) as u32
        };
        let sync = if r & 8 == 0 {
            0
        } else {
            0xf400_0000 | ((raw >> 9) as u32 & 0x00ff_ffff)
        };
        let flags = 1 << pick(32, 20) | pick(32, 30) as u32;
        let flags = if r & 16 == 0 {
            pick(32, 30) as u32
        } else {
            flags
        };
        let range = ((raw >> 3) as u32, (raw >> 30) as u32 * (r >> 5 & 1) as u32);
        let mode = [0, 1, 2, 2, 5][pick(5, 40)];
        push(make(
            mode,
            flags,
            table,
            entries,
            router,
            1 + (raw >> 50) as u32,
            range,
            sync,
        ));
    }
    for flags in (0..64).chain((6..32).map(|bit| 1 << bit)) {
        for operand_sel in [0, 1, 2, 3, u32::MAX] {
            for addr_eng0 in TABLES {
                for addr_eng1 in TABLES {
                    let e = G2cfMmeEntryV1 {
                        flags,
                        operand_sel,
                        addr_eng0,
                        addr_eng1,
                        ..Default::default()
                    };
                    out.push((format!("entry {}", hex(&e.to_le_bytes())), entry(&e)));
                }
            }
        }
    }
    out
}

#[test]
fn the_compared_cases_reach_every_answer() {
    let answers = [
        "stock", "window ", "ok", "fault 3", "fault 4", "fault 6", "fault 7", "fault 8",
    ];
    assert_reached(&cases(), &answers, 100);
}

#[test]
#[ignore = "writes G2CF_CASES for scripts/check_proofs.py"]
fn writes_the_cases() {
    let mut cases = cases();
    for line in FIXTURES.lines().filter(|l| !l.starts_with('#')) {
        let f: Vec<&str> = line.split(' ').collect();
        let at = if f[0] == "ctrl" { 10 } else { 7 };
        cases.push((format!("{} {}", f[0], f[at]), f[at + 1..].join(" ")));
    }
    write(&cases);
}
