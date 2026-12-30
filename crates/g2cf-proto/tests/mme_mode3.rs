// SPDX-License-Identifier: MIT OR Apache-2.0
//! Hold the public mode 3 checks (V2, Compact and profiles) to literal byte
//! fixtures, and compare them with the separately proved OpenRattle program
//! and with the profile rules of the firmware, compiled for the host.
mod admission;
use admission::{assert_reached, bytes, counters, hex, random, write};
use g2cf_proto::mme_indirect::{profile::*, *};
use std::sync::OnceLock;

const FIXTURES: &str = include_str!("fixtures/mme_mode3.txt");
const HBM: u64 = 0x1001_6000_0000_0000;
const HBM_END: u64 = HBM + (1 << 40);
const SRAM: u64 = g2cf_proto::mem_map::SRAM_BASE_ADDR;
const SRAM_END: u64 = SRAM + g2cf_proto::mem_map::SRAM_SIZE;
// Where `n:LAST` stops, two numbers before the last one that exists.
const LAST: u32 = MAX_SEQ - 2;

fn number(text: &str) -> u64 {
    u64::from_str_radix(text, 16).unwrap()
}

fn small(text: &str) -> u32 {
    number(text).try_into().unwrap()
}

fn plain(answer: Result<(), u32>) -> String {
    match answer {
        Ok(()) => "ok".into(),
        Err(code) => format!("fault {code}"),
    }
}

fn blocks<T>(text: &str, size: usize, read: impl Fn(&[u8]) -> T) -> Vec<T> {
    let raw = bytes(text);
    assert!(raw.len().is_multiple_of(size));
    raw.chunks(size).map(read).collect()
}

fn pair(text: &str) -> [G2cfMmeCtrlV1; 2] {
    let both = blocks(text, 128, |b| G2cfMmeCtrlV1::from_le_bytes(b).unwrap());
    both.try_into().unwrap()
}

fn runs(text: &str) -> Vec<G2cfMmeCompactRun> {
    blocks(text, COMPACT_RUN_BYTES, |b| {
        G2cfMmeCompactRun::from_le_bytes(b).unwrap()
    })
}

/// Answer a question of the OpenRattle program with the public Rust functions.
fn answer(question: &str) -> String {
    let f: Vec<&str> = question.split(' ').collect();
    match f[0] {
        "ctrl" => {
            let c = G2cfMmeCtrlV1::from_le_bytes(&bytes(f[1])).unwrap();
            assert_eq!(c.mode, MODE_BUCKET_V2);
            match validate_ctrl_config(&c) {
                Ok(w) => {
                    let w = w.expect("mode 3 always has a window");
                    assert_eq!(w.win_ofs, 0);
                    format!(
                        "window {} {} {} {}",
                        w.win_msb, w.win_lsb, w.table_off, w.table_bytes
                    )
                }
                Err(code) => format!("fault {code}"),
            }
        }
        "pair" => plain(match f[1] {
            "v2" => validate_v2_pair(&pair(f[2])),
            "compact" => validate_compact_pair(&pair(f[2])),
            "profile" => validate_profile_pair(&pair(f[2])),
            other => panic!("unknown pair {other}"),
        }),
        "expert" => plain(validate_expert_v2(
            &G2cfMmeExpertV2::from_le_bytes(&bytes(f[1])).unwrap(),
        )),
        "slot" => {
            // COUNT*EXPERT stands for a table of equal experts.
            let (count, text) = match f[3].split_once('*') {
                Some((count, one)) => (number(count) as usize, one),
                None => (1, f[3]),
            };
            let table = blocks(text, G2CF_MME_EXPERT_SIZE_V2, |b| {
                G2cfMmeExpertV2::from_le_bytes(b).unwrap()
            })
            .repeat(count);
            let slot = G2cfMmeSlotV2::from_le_bytes(&bytes(f[2])).unwrap();
            plain(validate_slot_v2(&slot, &table, small(f[1])))
        }
        "runs" => plain(validate_compact_runs_with_caps(
            &runs(f[3]),
            small(f[2]),
            small(f[1]),
        )),
        "word" => {
            let word = G2cfMmeCompactSlot::from_le_bytes(&bytes(f[1])).unwrap();
            plain(word.validate(&runs(f[2])[0]))
        }
        "command" => match decode_cmd(small(f[1]), small(f[2])) {
            Ok((op, slot, seq)) => {
                assert_eq!(encode_cmd(op, slot, seq), Ok(small(f[1])));
                format!("command {op} {slot} {seq}")
            }
            Err(code) => format!("fault {code}"),
        },
        "encode" => match encode_cmd(small(f[1]), small(f[2]), small(f[3])) {
            Ok(word) => format!("word {word}"),
            Err(code) => format!("fault {code}"),
        },
        "rebase" => match select_rebase(small(f[1]), small(f[2]), small(f[3])) {
            Ok(at) => format!("start {at}"),
            Err(code) => format!("fault {code}"),
        },
        "table" => table(&f[1..]),
        other => panic!("unknown question {other}"),
    }
}

// Deselects are the only steps that an empty table takes.
fn almost_used_up() -> ProfileTable {
    static TABLE: OnceLock<ProfileTable> = OnceLock::new();
    let count = || {
        let mut t = ProfileTable::new();
        for seq in 1..=LAST {
            t.commit_deselect(seq).unwrap();
        }
        t
    };
    TABLE.get_or_init(count).clone()
}

fn table(steps: &[&str]) -> String {
    let mut t = ProfileTable::new();
    let mut out = String::new();
    for (at, step) in steps.iter().enumerate() {
        let part: Vec<&str> = step.split(':').collect();
        let slot = |at: usize| u8::try_from(number(part[at])).unwrap();
        let before = t.clone();
        let next = t.last_seq() + 1;
        let command = match part[0] {
            "n" => {
                assert_eq!((at, small(part[1])), (0, LAST));
                t = almost_used_up();
                continue;
            }
            "i" => {
                let address = number(part[4]);
                let desc = ProfileSlot {
                    flags: small(part[3]),
                    table_hbm_addr_lo: address as u32,
                    table_hbm_addr_hi: (address >> 32) as u32,
                    router_hbm_off: small(part[5]),
                    router_entries: small(part[6]),
                    sync_sob_lbu_addr: small(part[7]),
                    first_run: number(part[8]).try_into().unwrap(),
                    run_count: number(part[9]).try_into().unwrap(),
                };
                // The records have their own question. These cover all routes.
                let count = u32::from(desc.run_count);
                let records: Vec<_> = (1..=count)
                    .map(|end| {
                        if end == count {
                            desc.router_entries
                        } else {
                            end
                        }
                    })
                    .map(G2cfMmeCompactRun::passthrough)
                    .collect();
                t.prepare_install_with_caps(slot(1), &desc, &records, small(part[2]))
                    .inspect(|_| t.commit_install(slot(1), desc, next).unwrap())
            }
            "s" => t.prepare_select(slot(1), small(part[2])).map(|(cmd, at)| {
                t.commit_select(slot(1), next).unwrap();
                out.push_str(&format!("@{at} "));
                cmd
            }),
            "d" => t
                .prepare_deselect()
                .inspect(|_| t.commit_deselect(next).unwrap()),
            "e" => t
                .prepare_evict(slot(1))
                .inspect(|_| t.commit_evict(slot(1), next).unwrap()),
            "x" => t
                .prepare_evict_all()
                .inspect(|_| t.commit_evict_all(next).unwrap()),
            other => panic!("unknown step {other}"),
        };
        match command {
            Ok(command) => out.push_str(&format!("{command:x} ")),
            Err(code) => {
                assert_eq!(t, before);
                out.push_str(&format!("fault{code} "));
            }
        }
    }
    let active = t.active_slot().map_or(16, u32::from);
    out + &format!(
        "{:x} {active} {} {}",
        t.installed_mask(),
        t.used_runs(),
        t.last_seq()
    )
}

fn fixtures() -> impl Iterator<Item = [&'static str; 3]> {
    FIXTURES
        .lines()
        .filter(|l| !l.starts_with('#'))
        .map(|l| l.split(" | ").collect::<Vec<_>>().try_into().unwrap())
}

// The fields as the fixture writes them, read back through the public types.
fn fields(question: &str) -> String {
    let f: Vec<&str> = question.split(' ').collect();
    match f[0] {
        "ctrl" => {
            let raw = bytes(f[1]);
            let c = G2cfMmeCtrlV1::from_le_bytes(&raw).unwrap();
            assert_eq!(c.to_le_bytes(), raw[..]);
            format!(
                "ctrl {:x} {:x} {} {:x} {} {} {} {:x}",
                c.flags,
                c.table_hbm_addr(),
                c.table_entries,
                c.router_hbm_off,
                c.router_entries,
                c.wd_seq_start,
                c.wd_seq_end,
                c.sync_sob_lbu_addr
            )
        }
        "pair" => {
            let show = |c: &G2cfMmeCtrlV1| {
                format!(
                    " {:x} {} {} {} {}",
                    c.caps, c.cfg_seq, c.ack_seq, c.fault_code, c.ack_status
                )
            };
            let [first, second] = pair(f[2]);
            format!("pair{}{}", show(&first), show(&second))
        }
        "expert" => {
            let raw = bytes(f[1]);
            let e = G2cfMmeExpertV2::from_le_bytes(&raw).unwrap();
            assert_eq!(e.to_le_bytes(), raw[..]);
            let ([a0, a1], [b0, b1], [c0, c1]) = (e.a, e.b, e.c);
            format!(
                "expert {a0:x} {a1:x} {b0:x} {b1:x} {c0:x} {c1:x} {} {} {} {:x}",
                e.k, e.n, e.capacity, e.flags
            )
        }
        "slot" => {
            let raw = bytes(f[2]);
            let s = G2cfMmeSlotV2::from_le_bytes(&raw).unwrap();
            assert_eq!(s.to_le_bytes(), raw[..]);
            format!(
                "slot {} {} {} {} {:x} {:x}",
                s.expert_id, s.a_row_off, s.c_row_off, s.m_rows, s.fp8_bias, s.flags
            )
        }
        "runs" => {
            let r = runs(f[3])[0];
            assert_eq!(hex(&r.to_le_bytes()), f[3]);
            let [lda, ldb, ldc, _] = r.reserved;
            format!(
                "run {:x} {:x} {} {} {} {} {} {} {:x} {:x} {lda} {ldb} {ldc}",
                r.b[0],
                r.b[1],
                r.end,
                r.count,
                r.stride_bytes,
                r.k,
                r.n,
                r.max_rows,
                r.flags,
                r.fp8_bias
            )
        }
        "word" => {
            let raw = bytes(f[1]);
            let w = G2cfMmeCompactSlot::from_le_bytes(&raw).unwrap();
            assert_eq!(w.to_le_bytes(), raw[..]);
            format!("word {} {}", w.expert_id, w.m_rows)
        }
        "command" => {
            let w = small(f[1]);
            let (op, slot) = (w >> OP_SHIFT & OP_MASK, w >> SLOT_SHIFT & SLOT_MASK);
            format!("command {op} {slot} {}", w & SEQ_MASK)
        }
        "rebase" => format!("rebase {} {} {}", f[1], small(f[2]), small(f[3])),
        "table" => format!("table {}", f.len() - 1),
        other => panic!("unknown question {other}"),
    }
}

#[test]
fn literal_blocks_decode_and_answer_as_written() {
    let mut n = 0;
    for [want, question, written] in fixtures() {
        assert_eq!(fields(question), want);
        assert_eq!(answer(question), written, "{want}");
        n += 1;
    }
    assert_eq!(n, 196);
}

// The firmware only takes commands apart, so these are not in its fixtures.
// The program is held to the same literals in openrattle/proofs.toml.
#[test]
fn literal_commands_encode_as_written() {
    for (question, written) in [
        ("encode 1 0 1", "word 268435457"),
        ("encode 3 f 2", "word 1056964610"),
        ("encode 5 0 ffffff", "word 1358954495"),
        ("encode 1 0 0", "fault 6"),
        ("encode 1 0 1000000", "fault 6"),
        ("encode 1 10 1", "fault 6"),
        ("encode 0 0 1", "fault 6"),
        ("encode 6 0 1", "fault 6"),
        ("encode 2 1 1", "fault 6"),
        ("encode 5 1 1", "fault 6"),
    ] {
        assert_eq!(answer(question), written, "{question}");
    }
}

struct Pick<F>(F);

impl<F: FnMut() -> u64> Pick<F> {
    fn of<T: Copy>(&mut self, from: &[T]) -> T {
        from[((self.0)() >> 17) as usize % from.len()]
    }

    // One time in `n`.
    fn odd(&mut self, n: u64) -> bool {
        ((self.0)() >> 23).is_multiple_of(n)
    }
}

fn configurations(ask: &mut impl FnMut(String), pick: &mut Pick<impl FnMut() -> u64>) {
    const FLAGS: [u32; 12] = [
        0, 8, 0x1f, 0x20, 0x100, 0x108, 0x11f, 0x120, 0x200, 0x300, 0x31f, 0x500,
    ];
    const TABLES: [u64; 8] = [
        HBM,
        HBM + 0x1000,
        HBM + 0x1020,
        HBM + 0x0fff_8000,
        HBM + 0x0fff_ffc0,
        HBM + 0x2000_1000,
        HBM - 64,
        HBM_END,
    ];
    const ENTRIES: [u32; 7] = [0, 1, 2, 512, 513, 65_536, 65_537];
    const SLOTS: [u32; 9] = [
        0,
        2,
        4,
        32,
        0x2000,
        0x9000,
        0x0ffc_0000,
        0x0fff_fffc,
        u32::MAX - 3,
    ];
    const COUNTS: [u32; 7] = [0, 1, 128, 1024, 1025, 65_536, 65_537];
    const SYNCS: [u32; 8] = [
        0,
        4,
        0xf410_0000,
        0xf410_7ffc,
        0xf410_8000,
        0xf450_0002,
        0xf470_7ffc,
        0xf490_0000,
    ];
    let mut push = |flags, table: u64, entries, slots, count, range: (u32, u32), sync| {
        let mut c = G2cfMmeCtrlV1 {
            mode: MODE_BUCKET_V2,
            flags,
            table_entries: entries,
            router_hbm_off: slots,
            router_entries: count,
            wd_seq_start: range.0,
            wd_seq_end: range.1,
            sync_sob_lbu_addr: sync,
            ..Default::default()
        };
        c.set_table_hbm_addr(table);
        ask(format!("ctrl {}", hex(&c.to_le_bytes())));
    };
    for flags in FLAGS {
        for table in TABLES {
            for entries in ENTRIES {
                for slots in SLOTS {
                    for count in COUNTS {
                        push(flags, table, entries, slots, count, (0, 0), 0);
                    }
                }
            }
        }
    }
    for flags in (0..12).map(|bit| 1 << bit).chain(FLAGS) {
        for sync in SYNCS {
            for range in [(0, 0), (4, 4), (4, 5), (u32::MAX, 0)] {
                push(flags, HBM + 0x1000, 8, 0x2000, 64, range, sync);
            }
        }
    }
    // Every counter edge, and every byte offset up to the next record.
    for flags in [0, 0x100] {
        for sync in counters() {
            push(flags, HBM + 0x1000, 8, 0x2000, 64, (0, 0), sync);
        }
        for off in 0..=64 {
            push(
                flags,
                HBM + 0x1000 + u64::from(off),
                8,
                0x2000,
                64,
                (0, 0),
                0,
            );
            push(flags, HBM + 0x1000, 8, 0x2000 + off, 64, (0, 0), 0);
        }
    }
    for _ in 0..20_000 {
        let compact = pick.odd(2);
        let stride: u64 = if compact { 4 } else { 32 };
        let entries = 1 + (pick.0)() % if compact { 520 } else { 66_000 };
        let count = 1 + (pick.0)() % 66_000;
        let off = ((pick.0)() % (1 << 28)) & !63;
        // Near the table, where the two ranges just meet or just overlap.
        let step = stride * ((pick.0)() % 4);
        let slots = match (pick.0)() % 4 {
            0 => off + entries * 64 + step,
            1 => (off + entries * 64).saturating_sub(step),
            2 => (off + step).saturating_sub(count * stride),
            _ => ((pick.0)() % (1 << 28)) & !(stride - 1),
        };
        let bank = ((pick.0)() % (1 << 12)) << 28;
        let flags = u32::from(compact) << 8 | pick.of(&[0, 0, 1, 7, 8]);
        let sync = pick.of(&SYNCS);
        push(
            flags,
            HBM + bank + off,
            entries as u32,
            slots as u32,
            count as u32,
            (0, 0),
            sync,
        );
    }
}

fn pairs(ask: &mut impl FnMut(String)) {
    let core = |engine: u32, caps| G2cfMmeCtrlV1 {
        magic: G2CF_MME_MAGIC,
        abi_version: G2CF_MME_ABI_VERSION,
        state: STATE_RUN,
        caps,
        arc_num: 31 + engine,
        engine_index: engine,
        cfg_seq: 5,
        ack_seq: 5,
        ..Default::default()
    };
    // One changed field at a time, counted by the first number.
    let change = |c: &mut G2cfMmeCtrlV1, what: u32| match what {
        0 => {}
        1 => c.magic += 1,
        2 => c.abi_version = 2,
        3 => c.state = 0,
        4 => c.ack_seq = 4,
        5 => (c.cfg_seq, c.ack_seq) = (6, 6),
        6 => c.fault_code = 7,
        7 => c.ack_status = 9,
        8 => c.engine_index ^= 1,
        9 => c.arc_num = 63 - c.arc_num,
        10 => c.arc_num = 30,
        11 => c.arc_num = u32::MAX,
        bit => c.caps ^= 1 << (bit - 12),
    };
    for kind in ["v2", "compact", "profile"] {
        for caps in [0xff, 0x1ff, 0x7ff, 0x7fff, 0xffff_ffff] {
            for first in 0..44 {
                for second in 0..44 {
                    let (mut one, mut two) = (core(0, caps), core(1, caps));
                    change(&mut one, first);
                    change(&mut two, second);
                    let blocks = hex(&one.to_le_bytes()) + &hex(&two.to_le_bytes());
                    ask(format!("pair {kind} {blocks}"));
                }
            }
        }
    }
}

// Addresses around each edge of a range of `size` bytes.
fn around(size: u64) -> [u64; 16] {
    [
        HBM,
        HBM + 1,
        HBM + 2,
        HBM - 1,
        HBM - 2,
        HBM_END - size,
        (HBM_END - size) + 1,
        (HBM_END - size) + 2,
        SRAM,
        SRAM - 1,
        SRAM - 2,
        SRAM_END - size,
        (SRAM_END - size) + 1,
        (SRAM_END - size) + 2,
        0,
        u64::MAX - 1,
    ]
}

fn experts(ask: &mut impl FnMut(String), pick: &mut Pick<impl FnMut() -> u64>) {
    const DIMENSIONS: [u32; 9] = [1, 2, 64, 256, 32_768, 65_535, 65_536, 65_537, 0];
    for i in 0..60_000 {
        let flags = pick.of(&[0, 1, 0, 1, 0, 1, 2, 3, 1 << 31]);
        let rare = if pick.odd(8) { 9 } else { 6 };
        let (k, n, rows) = (
            pick.of(&DIMENSIONS[..rare]),
            pick.of(&DIMENSIONS[..rare]),
            pick.of(&DIMENSIONS[..rare]),
        );
        let input = if flags == 1 { 1 } else { 2 };
        let size = |x: u32, y: u32, bytes: u64| u64::from(x) * u64::from(y) * bytes;
        let (a, b, c) = (size(rows, k, input), size(k, n, input), size(rows, n, 2));
        let mut e = G2cfMmeExpertV2 {
            a: [HBM; 2],
            b: [HBM; 2],
            c: [HBM; 2],
            k,
            n,
            capacity: rows,
            flags,
        };
        match i % 7 {
            0 => e.a[0] = pick.of(&around(a)),
            1 => e.a[1] = pick.of(&around(a)),
            2 => e.b[0] = pick.of(&around(b)),
            3 => e.b[1] = pick.of(&around(b)),
            4 => e.c[0] = pick.of(&around(c)),
            5 => e.c[1] = pick.of(&around(c)),
            _ => {}
        }
        let block = hex(&e.to_le_bytes());
        ask(format!("expert {block}"));
        let edge = |pick: &mut Pick<_>| pick.of(&[0, 0, 1, rows / 2, rows, u32::MAX]);
        let s = G2cfMmeSlotV2 {
            expert_id: pick.of(&[0, 1, 1, 1, 2]),
            a_row_off: edge(pick),
            c_row_off: edge(pick),
            m_rows: pick.of(&[0, 1, 1, rows / 2, rows, 2048, 2049]),
            fp8_bias: pick.of(&[0, 0x33, 0xb7, 0xff, 0x32, 0x133]),
            flags: 0,
            reserved: [0, 0],
        };
        let most = pick.of(&[0, 1, 64, 2048, u32::MAX]);
        let other = hex(&G2cfMmeExpertV2 { k: 0, ..e }.to_le_bytes());
        let block = hex(&s.to_le_bytes());
        ask(format!(
            "slot {most:x} {block} {other}{}",
            hex(&e.to_le_bytes())
        ));
    }
    // One expert more than a table may have, for a slot that needs it or not.
    let good = G2cfMmeExpertV2 {
        a: [HBM; 2],
        b: [HBM; 2],
        c: [HBM; 2],
        k: 64,
        n: 64,
        capacity: 64,
        flags: 1,
    };
    for count in [2u32, 65_535, 65_536, 65_537] {
        for expert_id in [0, 1, 65_534, 65_535, 65_536, u32::MAX] {
            for m_rows in [0, 1] {
                let slot = G2cfMmeSlotV2 {
                    expert_id,
                    m_rows,
                    fp8_bias: 0x33,
                    ..Default::default()
                };
                ask(format!(
                    "slot 40 {} {count:x}*{}",
                    hex(&slot.to_le_bytes()),
                    hex(&good.to_le_bytes())
                ));
            }
        }
    }
    let table = hex(&G2cfMmeExpertV2::default().to_le_bytes());
    for flags in [0, 1, 2, 3, 4, 1 << 31] {
        for fp8_bias in (0..=0x200).chain([1 << 31 | 0x33]) {
            for changed in 0..7 {
                let mut words = [0u32; 8];
                (words[4], words[5]) = (fp8_bias, flags);
                if changed < 6 {
                    words[[0, 1, 2, 3, 6, 7][changed]] = 1;
                }
                let raw: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
                ask(format!("slot 40 {} {table}", hex(&raw)));
            }
        }
    }
}

fn run_tables(ask: &mut impl FnMut(String), pick: &mut Pick<impl FnMut() -> u64>) {
    let caps = [0x1ff, 0x9ff, 0x11ff, 0x51ff, 0x7fff, 0x7fff, u32::MAX, 0xff];
    let mut question = |caps: u32, slots: u32, all: &[G2cfMmeCompactRun]| {
        let text: String = all.iter().map(|r| hex(&r.to_le_bytes())).collect();
        ask(format!("runs {caps:x} {slots:x} {text}"));
    };
    let make = |pick: &mut Pick<_>, end| {
        let flags = pick.of(&[0u32, 1, 4, 5, 13, 0, 1, 4, 5, 13, 2, 3, 6, 8, 9, 12, 15, 21]);
        let odd = pick.odd(6);
        let k: u32 = pick.of(&if odd {
            [0, 1, 63, 96, 8320, 65_537]
        } else {
            [64, 128, 256, 1024, 8192, 192]
        });
        let n: u32 = pick.of(&if odd {
            [0, 1, 4097, 65_536, 65_537, 3]
        } else {
            [1, 2, 64, 1000, 4096, 7]
        });
        let wide = if flags & 8 != 0 { k } else { n };
        let room = |pick: &mut Pick<_>, least: u32| {
            let of = [
                least,
                least,
                least + 1,
                65_536,
                65_537,
                least.wrapping_sub(1),
            ];
            pick.of(&of[..if odd { 6 } else { 4 }])
        };
        let pitches = if flags & 4 != 0 {
            [room(pick, k), room(pick, wide), room(pick, n), 0]
        } else {
            [0; 4]
        };
        let fp8 = flags & 1 != 0;
        let width: u64 = if fp8 { 1 } else { 2 };
        let ldb = if flags & 4 != 0 { pitches[1] } else { wide };
        let high = if flags & 8 != 0 { n } else { k };
        let one = (u64::from(high.max(1) - 1) * u64::from(ldb) + u64::from(wide)) * width;
        let stride = pick.of(&[
            one,
            one,
            one + width,
            one + 1,
            one.saturating_sub(1),
            1 << 31,
        ]) as u32;
        let count = pick.of(&[1u32, 1, 2, 3, 65_536, 65_537, 0]);
        let all = u64::from(count.max(1) - 1) * u64::from(stride) + one;
        let mut r = G2cfMmeCompactRun {
            b: [pick.of(&around(all)), pick.of(&around(all))],
            end,
            count,
            stride_bytes: stride,
            k,
            n,
            max_rows: pick.of(&[1, 8, 64, 65, 128, 129, 2048, 2049, 0]),
            flags,
            fp8_bias: pick.of(&if fp8 {
                [0x33, 0xb7, 0xff, 0]
            } else {
                [0, 0, 0, 0x33]
            }),
            reserved: pitches,
        };
        if flags == COMPACT_PASSTHROUGH && !odd {
            r = G2cfMmeCompactRun::passthrough(end);
        }
        // Most tables would fail at an address. Half of them have good ones.
        if pick.odd(2) {
            let space = if pick.odd(2) { HBM } else { SRAM };
            r.b = [
                space,
                if space == HBM {
                    HBM_END - all
                } else {
                    SRAM_END - all
                },
            ];
            r.b[1] &= !(width - 1);
        }
        if pick.odd(40) {
            r.reserved[3] = 1;
        }
        r
    };
    for _ in 0..120_000 {
        let end = pick.of(&[64, 64, 64, 64, 63, 65, 0]);
        let r = make(pick, end);
        question(pick.of(&caps), 64, &[r]);
    }
    for _ in 0..20_000 {
        let mut end = 0;
        let all: Vec<_> = (0..pick.of(&[2, 3, 5]))
            .map(|_| {
                end += pick.of(&[1u32, 1, 1, 1, 7, 100, 0]);
                match pick.odd(2) {
                    true => G2cfMmeCompactRun::passthrough(end),
                    false => make(pick, end),
                }
            })
            .collect();
        question(0x7fff, end + u32::from(pick.odd(9)), &all);
    }
    // One size at a time on either side of its limit in an otherwise valid run.
    let sizes: [(usize, &[u32]); 4] = [
        (0, &[0, 1, 65_535, 65_536, 65_537]),
        (
            1,
            &[
                0, 1, 63, 64, 65, 127, 128, 192, 8128, 8192, 8256, 8320, 65_535, 65_536, 65_537,
            ],
        ),
        (2, &[0, 1, 4095, 4096, 4097, 65_535, 65_536, 65_537]),
        (3, &[0, 1, 64, 65, 128, 129, 2047, 2048, 2049]),
    ];
    for (flags, caps) in [
        (0, 0x1ff),
        (1, 0x1ff),
        (4, 0x7fff),
        (5, 0x7fff),
        (13, 0x7fff),
        (4, 0x3fff),
    ] {
        for (at, values) in sizes {
            for &value in values {
                let mut size = [2, 128, 2, 64];
                size[at] = value;
                let [count, k, n, max_rows] = size;
                let row = if flags & 8 != 0 { k } else { n };
                let run = G2cfMmeCompactRun {
                    b: [HBM, HBM + (1 << 38)],
                    end: 64,
                    count,
                    stride_bytes: 1 << 20,
                    k,
                    n,
                    max_rows,
                    flags,
                    fp8_bias: if flags & 1 != 0 { 0x33 } else { 0 },
                    reserved: if flags & 4 != 0 {
                        [k, row, n, 0]
                    } else {
                        [0; 4]
                    },
                };
                question(caps, 64, &[run]);
            }
        }
    }
    // Exactly one pitch at a time on either side of its two limits.
    for flags in [4, 5, 13] {
        for (k, n) in [(128, 64), (128, 128), (256, 7), (8192, 4096)] {
            let least = [k, if flags & 8 != 0 { k } else { n }, n];
            for at in 0..3 {
                for pitch in [least[at] - 1, least[at], 65_536, 65_537, u32::MAX] {
                    let mut pitches = [least[0], least[1], least[2], 0];
                    pitches[at] = pitch;
                    let run = G2cfMmeCompactRun {
                        b: [HBM, HBM + (1 << 36)],
                        end: 64,
                        count: 3,
                        stride_bytes: 1 << 31,
                        k,
                        n,
                        max_rows: 64,
                        flags,
                        fp8_bias: if flags & 1 != 0 { 0x33 } else { 0 },
                        reserved: pitches,
                    };
                    question(0x7fff, 64, &[run]);
                }
            }
        }
    }
    for count in [0u32, 1, 511, 512, 513] {
        for slots in [count, count + 1, 65_536, 65_537, 0] {
            let all: Vec<_> = (1..=count)
                .map(|end| if end == count { slots } else { end })
                .map(G2cfMmeCompactRun::passthrough)
                .collect();
            question(0x1ff, slots, &all);
        }
    }
}

fn words(ask: &mut impl FnMut(String)) {
    for count in [0, 1, 3, 65_535, 65_536] {
        for max_rows in [0, 1, 8, 2048, u32::MAX] {
            let run = G2cfMmeCompactRun {
                count,
                max_rows,
                ..Default::default()
            };
            let run = hex(&run.to_le_bytes());
            for expert_id in [0, 1, 2, 3, 4, 65_534, 65_535] {
                for m_rows in [0, 1, 7, 8, 9, 2048, 2049, 65_535] {
                    let word = G2cfMmeCompactSlot { expert_id, m_rows };
                    ask(format!("word {} {run}", hex(&word.to_le_bytes())));
                }
            }
        }
    }
}

fn commands(ask: &mut impl FnMut(String), pick: &mut Pick<impl FnMut() -> u64>) {
    for last in [
        0,
        1,
        2,
        0x1234,
        LAST,
        MAX_SEQ - 1,
        MAX_SEQ,
        1 << 24,
        u32::MAX,
    ] {
        for top in 0..=0xff {
            for seq in [last.wrapping_add(1), last, last.wrapping_add(2), 0, MAX_SEQ] {
                ask(format!("command {:x} {last:x}", top << 24 | seq & SEQ_MASK));
            }
        }
    }
    // Every field on its own, also with values that no command word can hold.
    for op in (0..=8).chain([u32::MAX]) {
        for slot in (0..=17).chain([1 << 28, u32::MAX]) {
            for seq in [0, 1, 2, 0x1234, MAX_SEQ - 1, MAX_SEQ, MAX_SEQ + 1, u32::MAX] {
                ask(format!("encode {op:x} {slot:x} {seq:x}"));
            }
        }
    }
    const AT: [u32; 8] = [
        0,
        1,
        64,
        1 << 31,
        u32::MAX - 65,
        u32::MAX - 64,
        u32::MAX - 63,
        u32::MAX,
    ];
    for flags in (0..32).chain([0x100, 0x101, 0x102, 0x103, u32::MAX, u32::MAX - 3]) {
        for at in AT {
            for routes in [0, 1, 63, 64, 65, 65_536, u32::MAX] {
                ask(format!("rebase {flags:x} {at:x} {routes:x}"));
            }
        }
    }
    for i in 0..40_000 {
        let mut steps: Vec<String> = Vec::new();
        if i % 16 == 0 {
            steps.push(format!("n:{LAST:x}"));
        }
        // A table of large profiles is soon full, and one of small ones is not.
        let large = pick.odd(2);
        for _ in 0..pick.of(&[1, 4, 8, 14, 20]) {
            let slot = pick.of(&[0, 1, 2, 3, 3, 15, 16, 200]);
            steps.push(match (pick.0)() >> 9 & 15 {
                0..=6 => install(pick, slot, large),
                7..=9 => format!("s:{slot:x}:{:x}", pick.of(&AT)),
                10 => "d".into(),
                11..=14 => format!("e:{slot:x}"),
                _ => "x".into(),
            });
        }
        ask(format!("table {}", steps.join(" ")));
    }
}

/// One install into an empty table, a step on either side of every edge.
fn edges(ask: &mut impl FnMut(String)) {
    const WINDOW: u64 = 1 << 28;
    let mut one = |table: u64, router: u64, routes: u64, first: u32, count: u32| {
        ask(format!(
            "table i:0:7fff:100:{:x}:{router:x}:{routes:x}:0:{first:x}:{count:x}",
            HBM + table
        ));
    };
    for off in 0..=64 {
        one(0x10_0000 + off, 0, 512, 0, 8);
    }
    for back in 0..=5 {
        for count in 1..=5 {
            one(WINDOW - 64 * back, 0, 512, 0, count);
        }
    }
    let table = 0x40_0000;
    for routes in [8, 512, 65_536] {
        let bytes = routes * 4;
        for edge in [WINDOW - bytes, table - bytes, table + 8 * 64] {
            for step in 0..5 {
                one(table, edge + 4 * step - 8, routes, 0, 8);
            }
        }
    }
    for first in [0, 1, 504, 505, 511, 512, 513, 600, 1024, 65_535] {
        for count in [0, 1, 7, 8, 511, 512, 513, 65_535] {
            one(table, 0, 65_536, first, count);
        }
    }
}

/// More runs than routes comes before a bad table, a bad counter or both.
fn crowded(ask: &mut impl FnMut(String)) {
    for routes in [7, 8, 9] {
        for off in [0x10_0000, 0x10_0020] {
            for sync in [0, 4] {
                let table = HBM + off;
                ask(format!(
                    "table i:0:7fff:100:{table:x}:0:{routes:x}:{sync:x}:0:8"
                ));
            }
        }
    }
}

fn install(pick: &mut Pick<impl FnMut() -> u64>, slot: u8, large: bool) -> String {
    let grid = if large { 128 } else { 8 };
    let count = grid * (1 + ((pick.0)() >> 5) as u32 % 2) + u32::from(pick.odd(12));
    let first = grid * (((pick.0)() >> 5) as u32 % (512 / grid)) + u32::from(pick.odd(12));
    let (mut caps, mut flags, mut table, mut router, mut routes, mut sync) = (
        0x7fff,
        0x100 | pick.of(&[0, 0, 1, 2, 3, 0x200]),
        HBM + 0x10_0000,
        0,
        pick.of(&[512, 1024, 65_536]),
        pick.of(&[0u32, 0, 0xf410_0000, 0xf470_7ffc]),
    );
    match (pick.0)() >> 11 & 63 {
        0 => caps = pick.of(&[0x7ff, 0x3ff, 0x5ff, 0x1fff, 0, u32::MAX]),
        1 => flags = pick.of(&[0, 0x108, 0x11f, 0x120, 0x500, 0x300]),
        2 => table = pick.of(&[HBM - 64, HBM_END, HBM + 32, HBM, HBM + 0x0fff_ffc0]),
        3 => router = pick.of(&[2, 4, 0x0fff_fffc, 0x000f_f800, 0x10_0000, 0x11_0000]),
        4 => routes = pick.of(&[0, 1, 100, 65_537, u32::MAX]),
        5 => sync = pick.of(&[4, 0xf410_8000, 0xf450_0002]),
        _ => {}
    }
    format!(
        "i:{slot:x}:{caps:x}:{flags:x}:{table:x}:{router:x}:{routes:x}:{sync:x}:{first:x}:{count:x}"
    )
}

fn cases() -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = Vec::new();
    let mut ask = |question: String| {
        let answer = answer(&question);
        out.push((question, answer));
    };
    let mut pick = Pick(random());
    configurations(&mut ask, &mut pick);
    pairs(&mut ask);
    experts(&mut ask, &mut pick);
    run_tables(&mut ask, &mut pick);
    words(&mut ask);
    commands(&mut ask, &mut pick);
    edges(&mut ask);
    crowded(&mut ask);
    for [_, question, answer] in fixtures() {
        out.push((question.into(), answer.into()));
    }
    out
}

#[test]
fn the_compared_cases_reach_every_answer() {
    let mut by_kind: std::collections::BTreeMap<String, Vec<(String, String)>> = Default::default();
    for (question, answer) in cases() {
        let mut words = question.split(' ');
        let kind = match words.next().unwrap() {
            "pair" => format!("pair {}", words.next().unwrap()),
            kind => kind.into(),
        };
        by_kind.entry(kind).or_default().push((question, answer));
    }
    let expected: [(&str, &[&str]); 12] = [
        (
            "ctrl",
            &["window ", "fault 3", "fault 4", "fault 6", "fault 8"],
        ),
        (
            "pair v2",
            &["ok", "fault 1", "fault 6", "fault 7", "fault 9"],
        ),
        (
            "pair compact",
            &["ok", "fault 1", "fault 6", "fault 7", "fault 9"],
        ),
        (
            "pair profile",
            &["ok", "fault 1", "fault 6", "fault 7", "fault 9"],
        ),
        ("expert", &["ok", "fault 7", "fault 9"]),
        ("slot", &["ok", "fault 10", "fault 4", "fault 7", "fault 9"]),
        (
            "runs",
            &["ok", "fault 10", "fault 4", "fault 6", "fault 7", "fault 9"],
        ),
        ("word", &["ok", "fault 4", "fault 9"]),
        ("command", &["command ", "fault 6"]),
        ("encode", &["word ", "fault 6"]),
        ("rebase", &["start ", "fault 4", "fault 6"]),
        (
            "table",
            &[
                "30000001 ",
                "30fffffe ",
                "fault3 ",
                "fault4 ",
                "fault6 ",
                "fault8 ",
            ],
        ),
    ];
    assert_eq!(by_kind.len(), expected.len());
    for (kind, answers) in expected {
        println!("{kind}: {}", by_kind[kind].len());
        assert_reached(&by_kind[kind], answers, 20);
    }
}

#[test]
#[ignore = "writes G2CF_CASES for scripts/check_proofs.py"]
fn writes_the_cases() {
    write(&cases());
}
