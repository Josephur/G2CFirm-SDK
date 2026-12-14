// SPDX-License-Identifier: MIT OR Apache-2.0
use super::*;

fn takes<T: AsRef<[u8]>>(v: &[T]) -> Vec<&[u8]> {
    v.iter().map(AsRef::as_ref).collect()
}

fn pattern(rank: usize, n: usize) -> Vec<u8> {
    (0..n).map(|i| (i * 77 + rank * 47) as u8).collect()
}

#[test]
fn packed_order_with_unequal_and_empty_senders() {
    let lengths = [1, 129, 0, 383, 384, 385, 4016, 128, 256];
    let data: Vec<_> = lengths
        .iter()
        .enumerate()
        .map(|(i, &n)| pattern(i, n))
        .collect();
    let pieces = takes(&data);
    let seq = data.concat();
    let n = lengths.len();
    let g = LocalExchange::gather(&lengths).unwrap();
    assert_eq!(g.model(&pieces).unwrap(), std::slice::from_ref(&seq));
    let s = LocalExchange::scatter(&lengths).unwrap();
    assert_eq!(s.model(&[&seq]).unwrap(), data);
    let b = LocalExchange::broadcast(n, seq.len()).unwrap();
    assert_eq!(b.model(&[&seq]).unwrap(), vec![seq.clone(); n]);
    let all = LocalExchange::all_gather(&lengths).unwrap();
    assert_eq!(all.model(&pieces).unwrap(), vec![seq; n]);
    assert_eq!(g.copies(), s.copies());
    assert_eq!(g.copies() * n as u32, all.copies());
    assert_eq!(all.copies(), 72);
    for group in all.steps.chunks_exact(n) {
        let start = group[0].src;
        for (j, s) in group.iter().enumerate() {
            assert_eq!(s.origin, start);
            assert_eq!(s.src, if j == 0 { start } else { group[j - 1].dst });
            assert_eq!(s.target, (group[0].target + j) % n);
        }
    }
}

#[test]
fn variable_all_to_all_packs_by_sender() {
    for n in 1..=12 {
        let mut sizes = vec![];
        let mut tx = vec![Vec::new(); n];
        let mut rx = vec![Vec::new(); n];
        for (i, source) in tx.iter_mut().enumerate() {
            for (j, target) in rx.iter_mut().enumerate() {
                let bytes = if n > 1 && (i == 0 || j == n - 1) {
                    0
                } else {
                    (i * n + j) * 7 + 1
                };
                let chunk = pattern(i * n + j, bytes);
                sizes.push(bytes);
                source.extend_from_slice(&chunk);
                target.extend_from_slice(&chunk);
            }
        }
        let plan = LocalExchange::all_to_all(n, &sizes).unwrap();
        assert_eq!(
            plan.input_bytes(),
            tx.iter().map(Vec::len).collect::<Vec<_>>()
        );
        assert_eq!(
            plan.output_bytes(),
            rx.iter().map(Vec::len).collect::<Vec<_>>()
        );
        assert_eq!(plan.model(&takes(&tx)).unwrap(), rx);
        assert_eq!(
            plan.copies() as usize,
            sizes.iter().filter(|&&v| v != 0).count()
        );
        let mut ranges = Vec::new();
        for st in &plan.steps {
            assert_eq!(st.src, st.origin);
            assert_eq!((st.src | st.dst | st.bytes) & 127, 0);
            assert!(st.bytes >= 384 && st.len <= st.bytes);
            for p in [st.src, st.dst] {
                ranges.push(p..p + st.bytes);
            }
        }
        ranges.sort_by_key(|r| r.start);
        assert!(ranges[0].start >= 128);
        for pair in ranges.windows(2) {
            assert!(pair[0].end + 128 <= pair[1].start);
        }
        assert!(ranges.last().unwrap().end + 128 <= plan.arena_bytes());
        assert_eq!(plan.arena_bytes() % 4096, 0);
    }
}

#[test]
fn every_missing_hop_and_clobbered_guard_rejected() {
    let x = LocalExchange::all_gather(&[1, 7, 385]).unwrap();
    let b = x
        .seed(x.bytes + PAGE, &[&[0x5a], &[0xa5; 7], &[0xd3; 385]])
        .unwrap();
    for skip in 0..x.steps.len() {
        let mut got = b.clone();
        for (i, s) in x.steps.iter().enumerate() {
            if i != skip {
                got.copy_within(s.src..s.src + s.bytes, s.dst)
            }
        }
        assert_eq!(x.verify(b.clone(), &got), Err(Readback));
    }
    let mut got = b.clone();
    for st in &x.steps {
        for i in 0..st.bytes {
            assert_eq!(got[st.src + i], !b[st.dst + i]);
        }
        got.copy_within(st.src..st.src + st.bytes, st.dst);
    }
    assert!(x.verify(b.clone(), &got).is_ok());
    for i in 0..got.len() {
        got[i] ^= 1;
        assert_eq!(x.verify(b.clone(), &got), Err(Readback));
        got[i] ^= 1;
    }
    assert_eq!(x.verify(b, &got[1..]), Err(Readback));
}

#[test]
fn admission_before_allocation_and_issue() {
    for n in [0, 1, 2, 3, 128, 256] {
        assert!(LocalExchange::all_to_all(n, &[]).is_err());
        assert!(LocalExchange::scatter(&vec![0; n]).is_err());
    }
    for over in [
        usize::MAX,
        usize::MAX - 127,
        usize::MAX / 2,
        LocalExchange::MAX_BYTES,
    ] {
        assert!(LocalExchange::broadcast(over, 1).is_err());
        assert!(LocalExchange::all_to_all(over, &[1]).is_err());
        assert!(LocalExchange::all_gather(&[1, over]).is_err());
    }
    let limit = (LocalExchange::MAX_BYTES - 3 * LINE) / 2 / LINE * LINE;
    let plan = LocalExchange::broadcast(1, limit).unwrap();
    assert_eq!(plan.arena_bytes(), LocalExchange::MAX_BYTES);
    assert_eq!(
        LocalExchange::broadcast(1, limit + 1).unwrap_err(),
        Capacity
    );
    assert_eq!(LocalExchange::broadcast(0, 1).unwrap_err(), Shape);
    assert_eq!(LocalExchange::all_to_all(2, &[1, 2, 3]).unwrap_err(), Shape);
    assert_eq!(LocalExchange::all_gather(&[1; 182]).unwrap_err(), Capacity);
    let plan = LocalExchange::scatter(&[1, 2]).unwrap();
    assert_eq!(plan.seed(17, &[&[1, 2, 3]]), Err(Capacity));
    assert_eq!(plan.model(&[&[1], &[2, 3]]), Err(Input));
    assert_eq!(plan.model(&[&[1, 2]]), Err(Input));
    assert_eq!(plan.model(&[&[1, 2, 3, 4]]), Err(Input));
}

#[test]
fn full_block_overrun_changes_the_guard_even_for_identical_payloads() {
    let plan = LocalExchange::all_gather(&[1, 512, 1199]).unwrap();
    let seed = plan
        .seed(plan.bytes, &[&[0x5a], &[0x5a; 512], &[0x5a; 1199]])
        .unwrap();
    for excess in 0..plan.steps.len() {
        let mut actual = seed.clone();
        for (i, st) in plan.steps.iter().enumerate() {
            let n = st.bytes + usize::from(i == excess) * LINE;
            actual.copy_within(st.src..st.src + n, st.dst);
        }
        assert_eq!(plan.verify(seed.clone(), &actual), Err(Readback));
    }
}
