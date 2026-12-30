// SPDX-License-Identifier: MIT OR Apache-2.0
//! Exercise the public constructor with prechecked, whole-line transfers.
//! All fixture addresses and pitches are in 128-byte lines until serialization.
use g2cf_exec::{
    arena::{Arena, Span},
    packets::{
        PacketError, SyncPool,
        dag::{Dag, EdmaTransfer, Node, Operation},
    },
    tpc::Element,
};
use std::fmt::Write as _;

const DATA: u64 = 0x1001_6000_5100_0000;
const LINE: u32 = 128;

fn buffer(start: u64, bytes: u64) -> Span {
    Arena::hbm(start, bytes).unwrap().backing()
}

#[path = "dag_spans/numbering.rs"]
mod numbering;

#[derive(Clone)]
struct Transfer {
    src: u32,
    dst: u32,
    rows: u32,
    width: u32,
    read: u32,
    write: u32,
    kind: Element,
    after: Vec<usize>,
}

fn copy(src: u32, dst: u32, width: u32, after: &[usize]) -> Transfer {
    Transfer {
        src,
        dst,
        rows: 1,
        width,
        read: width,
        write: width,
        kind: Element::U8,
        after: after.to_vec(),
    }
}

fn instantiate(
    cap: u32,
    reuse: u32,
    copies: &[Transfer],
) -> (String, Vec<Node>, Span, Option<Span>) {
    let bytes = |n: u32| u64::from(n * LINE);
    let data = buffer(DATA, bytes(cap));
    let scratch = (reuse != 0).then(|| buffer(DATA, bytes(reuse)));
    let mut line = format!("{DATA} {} {} {}", data.bytes(), bytes(reuse), copies.len());
    let nodes: Vec<_> = copies
        .iter()
        .map(|c| {
            let src = DATA + bytes(c.src);
            let dst = DATA + bytes(c.dst);
            let width = c.width * LINE;
            let pitches = [c.read * LINE, c.write * LINE];
            write!(
                line,
                " {src} {dst} {} {width} {} {} {} {}",
                c.rows,
                pitches[0],
                pitches[1],
                c.kind as u32,
                c.after.len()
            )
            .unwrap();
            for p in &c.after {
                write!(line, " {p}").unwrap();
            }
            let transfer = EdmaTransfer::pitched(
                buffer(src, 1 << 20),
                buffer(dst, 1 << 20),
                c.rows,
                width,
                pitches,
                c.kind,
            )
            .unwrap();
            Node {
                op: Operation::Edma(transfer),
                after: c.after.clone(),
            }
        })
        .collect();
    (line, nodes, data, scratch)
}

fn encode(nodes: &[Node], data: Span, scratch: Option<Span>) -> Result<Dag, PacketError> {
    let pool = SyncPool::new(0x1000_007f_fc50_0000, 512, 8, 640, 24).unwrap();
    let commands = buffer(0x1001_6000_5000_0000, 8 << 20);
    Dag::new_reusing(nodes, &[data], scratch.as_slice(), commands, &[], &pool)
}

fn case(cap: u32, reuse: u32, copies: &[Transfer]) -> (String, String) {
    let (line, nodes, data, scratch) = instantiate(cap, reuse, copies);
    let answer = match encode(&nodes, data, scratch) {
        Ok(_) => "ok",
        Err(PacketError::Empty) => "empty",
        Err(PacketError::Length) => "length",
        Err(PacketError::Job) => "job",
        Err(PacketError::Address) => "address",
        Err(e) => panic!("unexpected {e:?} for {line}"),
    };
    (line, answer.into())
}

// MAX_NODES and MAX_EDGES are private. Probe the public constructor with
// a bad first parent. The limit wins over Job only above the boundary.
fn boundary(sample: impl Fn(usize) -> (String, String)) -> [(String, String); 2] {
    let mut low = 1;
    let mut high = 4096;
    while high - low > 1 {
        let mid = (low + high) / 2;
        match sample(mid).1.as_str() {
            "length" => high = mid,
            "job" => low = mid,
            other => panic!("unexpected answer at {mid}: {other}"),
        }
    }
    let edges = [sample(low), sample(high)];
    assert_eq!(edges[0].1, "job");
    assert_eq!(edges[1].1, "length");
    println!("Job at {low}, Length at {high}");
    edges
}

fn graphs() -> Vec<(String, String)> {
    let mut cases = Vec::new();
    let mut seed = 0xc418_e399_deb7_106bu64;
    let mut roll = |n: u32| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed as u32 % n
    };
    for _ in 0..4096 {
        // Fan-in across a pitched view. Some reads need the recursive split.
        let rows = 2 + roll(5);
        let width = 1 + roll(3);
        let pitch = width + roll(4);
        let mut nodes: Vec<_> = (0..rows).map(|r| copy(64, r * pitch, width, &[])).collect();
        let reader = Transfer {
            rows,
            read: pitch,
            ..copy(0, 96, width, &(0..rows as usize).collect::<Vec<_>>())
        };
        nodes.push(reader);
        match roll(8) {
            0 => {
                nodes[rows as usize].after.pop();
            }
            1 => nodes[0].kind = Element::F32,
            2 => nodes[1].dst += 1,
            3 => nodes[0].dst = 48,
            _ => (),
        }
        cases.push(case(128, 0, &nodes));

        // A mixture of true, anti- and output dependencies, including
        // transitive paths, reverse indices, partial reuse and padding hits.
        let n = 1 + roll(8);
        let mut copies = Vec::new();
        for i in 0..n {
            let width = 1 + roll(3);
            let rows = 1 + roll(4);
            let (a, b) = (roll(10), 32 + roll(10));
            let (src, dst) = if roll(2) == 0 { (a, b) } else { (b, a) };
            let after = (0..i)
                .filter(|_| roll(3) == 0)
                .map(|j| j as usize)
                .collect();
            copies.push(Transfer {
                src,
                dst,
                rows,
                width,
                read: width + roll(4),
                write: width + roll(4),
                after,
                kind: if roll(4) == 0 {
                    Element::F32
                } else {
                    Element::U8
                },
            });
        }
        if roll(3) == 0 {
            copies.reverse();
            for c in &mut copies {
                for p in &mut c.after {
                    *p = n as usize - 1 - *p;
                }
            }
        }
        cases.push(case(64, [0, 32, 64][roll(3) as usize], &copies));

        // Competing errors: a bad edge precedes access, but a cycle may
        // leave a ready node with an invalid access. A bad reuse wins first.
        let cap = 33 + roll(4);
        let mut second = copy(32, 0, 1 + roll(4), &[0]);
        second.after = match roll(5) {
            0 => vec![0; 65],
            1 => vec![0, 0],
            2 => vec![2],
            3 => vec![1],
            _ => vec![0],
        };
        let first = copy(0, 32, 1 + roll(4), &[]);
        cases.push(case(
            cap,
            if roll(5) == 0 { cap + 1 } else { 0 },
            &[first, second],
        ));
    }
    // Read back exactly a pitched store, supersede both views in order,
    // then read the new contents. The third node has only a transitive
    // edge to the first. Shortening reuse by one line must refuse it.
    for rows in 2..=9 {
        for width in 1..=8 {
            for gap in 1..=8 {
                let pitch = width + gap;
                let end = (rows - 1) * pitch + width;
                let mut nodes = [
                    Transfer {
                        rows,
                        write: pitch,
                        ..copy(256, 0, width, &[])
                    },
                    Transfer {
                        rows,
                        read: pitch,
                        ..copy(0, 512, width, &[0])
                    },
                    copy(768, 0, end, &[1]),
                    copy(0, 1024, end, &[2]),
                ];
                for (reuse, answer) in [(end, "ok"), (end - 1, "address")] {
                    let sample = case(1280, reuse, &nodes);
                    assert_eq!(sample.1, answer, "{}", sample.0);
                    cases.push(sample);
                }
                nodes[2].after = vec![0];
                let missing = case(1280, end, &nodes);
                assert_eq!(missing.1, "address");
                cases.push(missing);
                nodes[1].read += 1;
                let changed = case(1280, end, &nodes[..2]);
                assert_eq!(changed.1, "address");
                cases.push(changed);
            }
        }
    }
    // A read cannot retire the writer and turn a second unordered
    // reader into a caller-input read.
    cases.push(case(
        64,
        0,
        &[
            copy(16, 0, 1, &[]),
            copy(0, 24, 1, &[0]),
            copy(0, 32, 1, &[]),
        ],
    ));
    // Equal spans still require equal element kinds.
    let mut reader = copy(0, 24, 1, &[0]);
    reader.kind = Element::F32;
    cases.push(case(64, 0, &[copy(16, 0, 1, &[]), reader]));
    // The frontier must consume these stores in reverse insertion order.
    cases.push(case(
        64,
        0,
        &[
            copy(16, 1, 1, &[]),
            copy(16, 0, 1, &[]),
            copy(0, 24, 2, &[0, 1]),
        ],
    ));
    // The writer stores exactly the bytes of the reader, densely or not, in
    // its format or in the other one.
    for rows in [1, 3] {
        for width in 1..=4 {
            for stored in [Element::U8, Element::F32] {
                for read in [Element::U8, Element::F32] {
                    let pitch = width + rows - 1;
                    let writer = Transfer {
                        rows,
                        write: pitch,
                        kind: stored,
                        ..copy(32, 0, width, &[])
                    };
                    let reader = Transfer {
                        rows,
                        read: pitch,
                        kind: read,
                        ..copy(0, 64, width, &[0])
                    };
                    let sample = case(128, 0, &[writer, reader]);
                    let same = stored as u32 == read as u32;
                    assert_eq!(sample.1, if same { "ok" } else { "address" });
                    cases.push(sample);
                }
            }
        }
    }
    // The same seven lines as (rows, width, pitch) of a writer with holes and
    // of its reader. Only an equal view is known to miss the holes.
    for writer in [(3, 1, 3), (2, 3, 4), (4, 1, 2)] {
        for reader in [(3, 1, 3), (2, 3, 4), (4, 1, 2), (2, 1, 6), (1, 7, 7)] {
            let view = |(rows, width, pitch), node: Transfer| Transfer {
                rows,
                width,
                read: pitch,
                write: pitch,
                ..node
            };
            let nodes = [
                view(writer, copy(32, 0, 1, &[])),
                view(reader, copy(0, 64, 1, &[0])),
            ];
            let sample = case(128, 0, &nodes);
            let same = writer == reader;
            assert_eq!(sample.1, if same { "ok" } else { "address" });
            cases.push(sample);
        }
    }
    // A reused destination that touches the source of the same copy.
    for (src, dst) in [(4, 5), (5, 4)] {
        let nodes = [
            copy(32, src, 1, &[]),
            copy(40, dst, 1, &[]),
            copy(src, dst, 1, &[0, 1]),
        ];
        let sample = case(64, 8, &nodes);
        assert_eq!(sample.1, "ok");
        cases.push(sample);
    }
    // Three rows at lines 0, 3 and 6, stored by two writers. Line 4 is a hole
    // between them, so the read splits into rows, and it may not have more rows
    // than writers. A third writer in the padding is enough.
    for (writers, answer) in [(2, "address"), (3, "ok")] {
        let stored = [(0, 4), (6, 1), (5, 1)];
        let mut nodes: Vec<_> = stored[..writers]
            .iter()
            .map(|&(dst, width)| copy(32, dst, width, &[]))
            .collect();
        nodes.push(Transfer {
            rows: 3,
            read: 3,
            ..copy(0, 64, 1, &(0..writers).collect::<Vec<_>>())
        });
        let sample = case(128, 0, &nodes);
        assert_eq!(sample.1, answer);
        cases.push(sample);
    }
    // The final read depends on the writer only through its second
    // parent. Following just the first parent loses that transitive edge.
    cases.push(case(
        1280,
        0,
        &[
            copy(256, 0, 1, &[]),
            copy(0, 512, 1, &[0]),
            copy(768, 600, 1, &[]),
            copy(0, 1024, 1, &[2, 1]),
        ],
    ));
    cases.extend(boundary(|n| {
        let mut nodes: Vec<_> = (0..n).map(|_| copy(0, 32, 1, &[])).collect();
        nodes[0].after.push(n);
        case(64, 0, &nodes)
    }));
    cases.extend(boundary(|n| case(64, 0, &[copy(0, 32, 1, &vec![1; n])])));
    cases.push(case(64, 0, &[]));
    assert_eq!(cases.len(), 14_396);
    cases
}

#[test]
fn every_answer_is_exercised() {
    let cases = graphs();
    for (answer, least) in [
        ("ok", 1000),
        ("address", 1000),
        ("length", 100),
        ("job", 100),
        ("empty", 1),
    ] {
        let n = cases.iter().filter(|(_, a)| a == answer).count();
        println!("{answer} {n}");
        assert!(n >= least);
    }
}

#[test]
#[ignore = "writes G2CF_CASES for scripts/check_proofs.py"]
fn writes_the_cases() {
    let path = std::env::var_os("G2CF_CASES").expect("set G2CF_CASES to a new file");
    let mut cases = graphs();
    cases.extend(numbering::cases());
    let text: String = cases.iter().map(|(q, a)| format!("{q}\t{a}\n")).collect();
    std::fs::write(path, text).unwrap();
}
