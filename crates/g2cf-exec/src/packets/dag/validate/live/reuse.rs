// SPDX-License-Identifier: MIT OR Apache-2.0
//! Enumerate competing reasons to refuse one ordinary write.
use super::writers::access;
use super::*;
use std::io::Write as _;

#[test]
#[ignore = "exports reuse decisions for the offline proof"]
fn writes_the_cases() {
    let file = std::fs::File::create(std::env::var_os("G2CF_CASES").unwrap()).unwrap();
    let mut out = std::io::BufWriter::new(file);
    let area = Arena::hbm(0x1001_6000_5000_0000, 256).unwrap().backing();
    let span = |lo, hi| area.subspan(lo, hi - lo).unwrap();
    let w = access(area, 16, 16, true);
    let grants = [
        vec![],
        vec![span(16, 32)],
        vec![span(12, 36)],
        vec![span(16, 28)],
        vec![span(20, 32)],
        vec![span(16, 24), span(24, 32)],
        vec![span(12, 28), span(20, 36)],
        vec![span(0, 4), span(16, 32)],
    ];
    let mut counts = [0usize; 2];
    for grants in &grants {
        check_reuse_spans(grants, &[area]).unwrap();
        for offsets in [&[][..], &[12, 32], &[12, 16], &[28, 32], &[20]] {
            let mut own = vec![w.clone()];
            own.extend(offsets.iter().map(|&at| access(area, at, 4, false)));
            for (lo, hi) in [
                (0, 16),
                (32, 36),
                (16, 32),
                (20, 24),
                (12, 20),
                (28, 36),
                (12, 36),
                (16, 20),
            ] {
                for bits in 0..32 {
                    // The second prior view forces a hit at a different
                    // index. Either view can be retired or unordered.
                    let prior = [
                        access(area, lo, hi - lo, bits & 1 != 0),
                        access(area, 28, 4, false),
                    ];
                    let mut live = Live::new(prior.iter().map(std::slice::from_ref));
                    let active = |i: usize| bits & (2 << i) != 0;
                    let ancestor = |i: usize| bits & (8 << i) != 0;
                    let write_span = |out: &mut std::io::BufWriter<_>, s: Span| {
                        write!(out, " {} {}", s.address(), s.address() + s.bytes()).unwrap();
                    };
                    write!(out, "reuse").unwrap();
                    write_span(&mut out, w.span);
                    write!(out, " {}", grants.len()).unwrap();
                    for &g in grants {
                        write_span(&mut out, g);
                    }
                    write!(out, " {}", offsets.len()).unwrap();
                    for r in &own[1..] {
                        write_span(&mut out, r.span);
                    }
                    write!(out, " {}", prior.len()).unwrap();
                    for (i, p) in prior.iter().enumerate() {
                        if active(i) {
                            live.add(i);
                        }
                        write_span(&mut out, p.span);
                        write!(
                            out,
                            " {} {} {}",
                            u8::from(p.write),
                            u8::from(active(i)),
                            u8::from(ancestor(i))
                        )
                        .unwrap();
                    }
                    let verdict = match check_reuse(&w, &own, &ancestor, &live, grants) {
                        Ok(()) => 0,
                        Err(PacketError::Address) => 1,
                        Err(e) => panic!("unexpected reuse result {e:?}"),
                    };
                    counts[verdict] += 1;
                    writeln!(out, "\t{}", ["ok", "address"][verdict]).unwrap();
                }
            }
        }
    }
    out.flush().unwrap();
    assert_eq!(counts, [3548, 6692]);
    println!("permitted, refused {counts:?}");
}
