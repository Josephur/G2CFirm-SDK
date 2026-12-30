// SPDX-License-Identifier: MIT OR Apache-2.0
//! Compare the live tree with a history of ordered reads and writes.
use super::*;
use std::io::Write as _;

pub(super) fn access(area: Span, offset: u64, bytes: u64, write: bool) -> Access {
    Access {
        span: area.subspan(offset, bytes).unwrap(),
        write,
        kind: Element::U32,
        dense: true,
        axes: vec![],
        raw_bytes: false,
    }
}

#[test]
fn partial_overwrite_cannot_turn_the_remainder_into_input() {
    let area = Arena::hbm(0x1001_6000_5000_0000, 256).unwrap().backing();
    let nodes = [access(area, 0, 16, true), access(area, 0, 8, true)];
    let mut live = Live::new(nodes.iter().map(std::slice::from_ref));
    live.add(0);
    assert!(matches!(
        check_reuse(&nodes[1], &nodes[1..], &|_| true, &live, &[area]),
        Err(PacketError::Address)
    ));
    // No retirement on refusal. The old store still owns the upper half.
    let tail = access(area, 8, 8, false);
    assert!(matches!(
        check_read(&tail, &|_| false, &live),
        Err(PacketError::Address)
    ));
    check_read(&tail, &|_| true, &live).unwrap();
}

#[test]
#[ignore = "exports Rust live writers for the offline proof"]
fn writes_the_cases() {
    let file = std::fs::File::create(std::env::var_os("G2CF_CASES").unwrap()).unwrap();
    let mut out = std::io::BufWriter::new(file);
    let area = Arena::hbm(0x1001_6000_5000_0000, 256).unwrap().backing();
    let mut seed = 0xe476_9708_1f43_a581u64;
    let mut pick = |n: u64| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed % n
    };
    let mut counts = [0usize; 3];
    let mut duplicates = 0;
    for round in 0..256 {
        let mut nodes: Vec<_> = (0..16)
            .map(|i| {
                // Growth in whole aligned blocks permits full replacement,
                // repeated stores, adjacency and merging many live writers.
                let bytes = 4 << (i / 4);
                access(area, pick(128 / bytes) * bytes, bytes, true)
            })
            .collect();
        // Each group of four includes a read of its preceding store.
        // A read must not retire a store or enter the writer index.
        for i in (2..nodes.len()).step_by(4) {
            nodes[i].span = nodes[i - 1].span;
            nodes[i].write = false;
        }
        let mut live = Live::new(nodes.iter().map(std::slice::from_ref));
        for (i, v) in nodes.iter().enumerate() {
            if v.write {
                check_reuse(v, std::slice::from_ref(v), &|_| true, &live, &[area]).unwrap();
            } else {
                check_read(v, &|_| true, &live).unwrap();
            }
            live.retire(i);
            live.add(i);
            let read = match (round + i) % 4 {
                0 => area,
                1 => v.span,
                2 => area.subspan(128, 4).unwrap(),
                _ => area.subspan(pick(32) * 4, 8).unwrap(),
            };
            let mut active = vec![false; i + 1];
            for (id, _) in live.overlapping(area) {
                active[id] = true;
            }
            let mut writers: Vec<_> = live.writers(read).map(|(id, _)| id).collect();
            counts[writers.len().min(2)] += 1;
            let mut emit = |live: &[bool], ids: &[usize], answer: &str| {
                write!(out, "writers {} {} {}", read.address(), read.bytes(), i + 1).unwrap();
                for (node, &bit) in nodes.iter().zip(live) {
                    write!(
                        out,
                        " {} {} {}",
                        node.span.address(),
                        node.span.bytes(),
                        u8::from(bit) + 2 * u8::from(!node.write)
                    )
                    .unwrap();
                }
                write!(out, " {}", ids.len()).unwrap();
                for id in ids {
                    write!(out, " {id}").unwrap();
                }
                writeln!(out, "\t{answer}").unwrap();
            };
            emit(&active, &writers, "ok");
            if round % 2 == 0 {
                active[i / 2] ^= true;
            } else if writers.is_empty() {
                writers.push(i);
            } else if round % 4 == 1 {
                writers.push(writers[0]);
                duplicates += 1;
            } else {
                writers.clear();
            }
            emit(&active, &writers, "invalid-certificate");
        }
    }
    out.flush().unwrap();
    assert_eq!(counts, [1594, 1503, 999]);
    assert_eq!(duplicates, 624);
    println!("zero, one, several writers {counts:?}, {duplicates} duplicated slots");
}
