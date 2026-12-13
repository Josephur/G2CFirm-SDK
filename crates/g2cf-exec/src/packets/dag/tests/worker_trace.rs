// SPDX-License-Identifier: MIT OR Apache-2.0
use super::*;

// Decode rank-selected static descriptors independently. The flattened
// QMAN stream must be exactly start, the original bytes, and the EB end.
// A merged start moves no yield past any original command.
fn check_worker_stream(original: &Dag, marked: &Dag, slot: WorkerSlot) {
    let read = |dag: &Dag| {
        let (job, d, s) = match dag.dispatches[slot.dispatch] {
            Dispatch::Single(j, d, s) => (j, d, s),
            Dispatch::Independent(pair)
            | Dispatch::Pipeline(pair)
            | Dispatch::Prefixed(pair)
            | Dispatch::Fused(pair)
            | Dispatch::Forward(pair) => pair
                .into_iter()
                .find(|(j, _, _)| j.group == slot.group)
                .unwrap(),
        };
        let start = (job.ecb - dag.storage.address() as u32) as usize;
        let dynamic = &dag.image[start..start + d as usize * 256];
        let stride = s as usize * 256;
        let list =
            start + dynamic.len() + usize::from(job.per_engine) * slot.rank as usize * stride;
        let mut words = dag.image[list..list + stride]
            .chunks_exact(4)
            .map(|v| u32::from_le_bytes(v.try_into().unwrap()));
        assert_eq!(words.next(), Some((stride as u32) << 8 | 32));
        let mut stream = Vec::new();
        let mut yields = Vec::new();
        loop {
            let control = words.next().unwrap();
            if control == 0x101 {
                break;
            }
            if control & 15 == 1 {
                for _ in 0..control >> 9 {
                    assert_eq!(words.next(), Some(0));
                }
                continue;
            }
            assert_eq!(control & 15, 5);
            assert_eq!(control >> 29, 1);
            let addr = job.program + u64::from(words.next().unwrap());
            let rank = (control >> 8) & 255;
            if rank != 254 && rank != slot.rank {
                continue;
            }
            let len = ((control >> 16) & 8191) as usize;
            assert!(len.is_multiple_of(8));
            let src = if addr >= marked.storage.address() {
                marked
            } else {
                original
            };
            let offset = (addr - src.storage.address()) as usize;
            stream.extend_from_slice(&src.image[offset..offset + len]);
            if control & 16 != 0 {
                yields.push(stream.len());
            }
        }
        (dynamic.to_vec(), stream, yields)
    };
    let (d, q, y) = read(original);
    let (new_d, new_q, new_y) = read(marked);
    assert_eq!(d, new_d);
    let dest = marked.storage.address() + slot.offset as u64;
    let start = engine::qman_timestamp(dest, false)
        .unwrap()
        .map(u32::to_le_bytes);
    let end = engine::qman_timestamp(dest + 128, true)
        .unwrap()
        .map(u32::to_le_bytes);
    assert_eq!(
        new_q,
        [start.as_flattened(), q.as_slice(), end.as_flattened()].concat()
    );
    assert_eq!(new_y, y.into_iter().map(|p| p + 16).collect::<Vec<_>>());
}

pub(super) fn check_streams(original: &Dag, expected: usize) {
    for packed in [false, true] {
        let bytes = original.worker_layout_pages(packed) * PAGE;
        assert!(bytes <= original.worker_pages() * PAGE);
        let (marked, slots) = original
            .worker_layout(span(8 << 20, bytes as u64), packed)
            .unwrap();
        assert_eq!(slots.len(), expected);
        assert_eq!(marked.windows, original.windows);
        assert_eq!(marked.counters(), original.counters());
        assert_eq!(marked.increments(), original.increments());
        if let Some(map) = original.dispatch_map() {
            let report = original.schedule_report();
            assert_eq!(map.len(), original.increments() as usize);
            let mut next_group = 0;
            for (i, entry) in map.iter().enumerate() {
                let ranks = slots.iter().filter(|s| s.dispatch == i).count();
                match *entry {
                    DispatchInfo::Work { group, tile } => {
                        if tile == 0 {
                            assert_eq!(group, next_group);
                            next_group += 1;
                        } else {
                            assert_eq!(
                                map[i - 1],
                                DispatchInfo::Work {
                                    group,
                                    tile: tile - 1
                                }
                            );
                        }
                        assert!(
                            original
                                .dispatch_nodes(i)
                                .is_some_and(|nodes| !nodes.is_empty())
                        );
                        let Some(report) = report else {
                            assert!(matches!(ranks, 2 | 24 | 26));
                            continue;
                        };
                        assert_eq!(
                            original.dispatch_nodes(i).unwrap(),
                            report.groups[group].nodes
                        );
                        assert_eq!(
                            ranks,
                            match report.groups[group].kind {
                                WorkKind::Matrix | WorkKind::MatrixRun => 2,
                                WorkKind::Tpc(_) => 24,
                                _ => 26,
                            }
                        );
                    }
                    DispatchInfo::Signal(_)
                    | DispatchInfo::TpcRelay
                    | DispatchInfo::SignalAndRelay => {
                        assert_eq!(ranks, 0);
                        assert!(original.dispatch_nodes(i).is_none());
                    }
                }
            }
            if let Some(report) = report {
                assert_eq!(next_group, report.groups.len());
            }
        }
        let mut next = 0;
        for slot in slots {
            assert!(slot.offset.is_multiple_of(256) && slot.offset >= next);
            next = slot.offset + 256;
            check_worker_stream(original, &marked, slot);
        }
    }
}

#[test]
fn gated_mme_and_large_two_wd_programs() {
    let original = build(&chain(12)).unwrap();
    assert!(original.worker_layout_pages(true) < original.worker_pages());
    check_streams(&original, 24);
    let k = kernel(&[0; 32]);
    let graph = Dag::new_chains(
        &triples(&k, 2),
        &[data()],
        span(0, 2 * MmeTpcMme::COMMAND_BYTES),
        &[(code(), &k)],
        &pool(),
        2,
    )
    .unwrap();
    check_streams(&graph, 2 * 26);
}

#[test]
fn every_one_chunk_descriptor_count_fits_the_packed_image() {
    let k = kernel(&[0; 32]);
    let tpc = Dag::new(
        &[Node {
            op: add(&k, 3, Cache::Prefetch),
            after: vec![],
        }],
        &[data()],
        commands(),
        &[(code(), &k)],
        &pool(),
    )
    .unwrap();
    for mut original in [build(&chain(1)).unwrap(), tpc] {
        let Dispatch::Single(job, 1, 1) = original.dispatches[0] else {
            panic!()
        };
        let base = (job.ecb - original.storage.address() as u32) as usize + 256;
        let lists = if job.per_engine { 2 } else { 1 };
        for count in 1..=31 {
            // Exercise the ECB grammar in isolation. Never submit this
            // synthetic static list paired with an unchanged dynamic list.
            for i in 0..lists {
                let pos = base + i * 256;
                let raw = &mut original.image[pos..pos + 256];
                let mut list = vec![(256 << 8) | 32];
                let desc = u32::from_le_bytes(raw[4..8].try_into().unwrap());
                let addr = u32::from_le_bytes(raw[8..12].try_into().unwrap());
                for _ in 0..count {
                    list.extend([desc, addr]);
                }
                list.push(0x101);
                if list.len() < 64 {
                    engine::finish_chunk(&mut list);
                }
                crate::packets::chain::write_words(raw, &list).unwrap();
            }
            check_streams(&original, job.group.engines() as usize);
        }
    }
}
