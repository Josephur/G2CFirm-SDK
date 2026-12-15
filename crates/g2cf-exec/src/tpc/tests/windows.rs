// SPDX-License-Identifier: MIT OR Apache-2.0
use super::*;

// Offline stand-ins only. Never execute synthetic instruction text.
fn member(text: &[u8]) -> Authenticated<'_> {
    KernelSpec {
        text_sha384: sha384(text),
        ..BF16_ADD
    }
    .authenticate(Kernel::binary(text).unwrap())
    .unwrap()
}

#[test]
fn authenticated_gaps_and_entry_bases() {
    let (owned, code, views) = allocations();
    let a = addon();
    let mut second = [0; 128];
    second[0] = 0x24 << 2; // relative jump, opcode classification only
    let b = member(&second);
    for offset in [128, 1024, 4096, 32640] {
        let layout = KernelWindow::new(&[(0, &a), (offset, &b)]).unwrap();
        let first = layout.entry(&a).unwrap();
        let last = layout.entry(&b).unwrap();
        let end = offset as usize + second.len();
        let mut want = vec![0; 65536];
        want[offset as usize..end].copy_from_slice(&second);
        assert_eq!(first.image(), want);
        assert_eq!(last.image(), want);
        assert_eq!(first.digest(), sha384(&want[..end]));
        assert_eq!(last.digest(), first.digest());
        assert_ne!(first.digest(), a.digest());
        let make = |k: &Authenticated<'_>, cache| {
            k.launch(&owned, code, &views, &[BIAS], SPACE, cache)
                .unwrap()
        };
        let start = make(&first, Cache::Prefetch);
        let fresh = make(&last, Cache::Prefetch);
        let resident = make(&last, Cache::Resident);
        let base = code.address();
        assert_eq!(&fresh.program()[..36], &start.program()[..36]);
        assert_eq!(fresh.program()[26], base as u32);
        assert_eq!(fresh.program()[28], (base >> 32) as u32);
        assert_eq!(fresh.program()[30], 32);
        assert_eq!(
            &fresh.program()[36..40],
            &[
                (base >> 32) as u32,
                0x81ba_e800,
                base as u32 + offset,
                0x81ba_e400
            ]
        );
        assert_eq!(fresh.program_after(&start).unwrap(), resident.program());
        assert_eq!(start.program_after(&fresh).unwrap(), &start.program()[36..]);
        assert_eq!(resident.program_after(&start), Err(Error::Job));
        assert_eq!(resident.program_after(&fresh).unwrap().len(), 2);
        assert_eq!(
            fresh.program_after(&make(&a, Cache::Prefetch)).unwrap(),
            fresh.program()
        );
        assert_eq!(
            make(&a, Cache::Resident).program_after(&fresh),
            Err(Error::Job)
        );
        assert!(
            last.launch(&owned, code, &views, &[0x7fc1], SPACE, Cache::Prefetch)
                .is_err()
        );
    }
}

#[test]
fn invalid_inventory_and_mixed_h6_are_rejected() {
    let a = addon();
    let b = member(&[0; 64]);
    let c = member(&[0; 96]);
    let layout = KernelWindow::new(&[(0, &a), (128, &b)]).unwrap();
    assert!(layout.entry(&c).is_err());
    let entry = layout.entry(&a).unwrap();
    assert!(layout.entry(&entry).is_err());
    assert!(KernelWindow::new(&[]).is_err());
    assert!(KernelWindow::new(&[(0, &a)]).is_err());
    for plan in [
        [(0, &a), (128, &a)],
        [(128, &a), (256, &b)],
        [(0, &a), (0, &b)],
        [(0, &a), (32, &b)],
        [(0, &a), (32768, &b)],
        [(0, &b), (128, &entry)],
        [(0, &b), (u32::MAX - 127, &a)],
    ] {
        assert!(KernelWindow::new(&plan).is_err());
    }
    let large = member(&[0; 256]);
    assert!(KernelWindow::new(&[(0, &large), (128, &a)]).is_err());
    assert!(KernelWindow::new(&[(0, &a), (256, &b), (128, &c)]).is_err());
    let mut lut = [0; 32];
    lut[..16].copy_from_slice(&(0x2fu128 << 45).to_le_bytes());
    let k = member(&lut);
    assert!(k.needs_h6());
    assert!(KernelWindow::new(&[(0, &a), (128, &k)]).is_err());
    let other = [lut, lut].concat();
    let k2 = member(&other);
    let pair = KernelWindow::new(&[(0, &k), (128, &k2)]).unwrap();
    let h6 = pair.entry(&k2).unwrap();
    let (owned, code, views) = allocations();
    assert!(h6.small_vlm());
    assert!(matches!(
        h6.launch(&owned, code, &views, &[BIAS], SPACE, Cache::Prefetch),
        Err(Error::Sync)
    ));
    let full = addon().with_full_prefetch();
    let layout = KernelWindow::new(&[(0, &full), (128, &b)]).unwrap();
    let k = layout.entry(&b).unwrap();
    assert_eq!(
        k.launch(&owned, code, &views, &[BIAS], SPACE, Cache::Prefetch)
            .unwrap()
            .program()[30],
        16
    );
}

#[test]
fn absolute_jump_in_any_arithmetic_slot_blocks_relocation() {
    let a = addon();
    let jump = 0x25 << 2;
    for (lo, hi) in [(jump, 0), (jump | 1, 1), (1, jump | 1)] {
        let mut text = [0; 64];
        text[32] = lo;
        text[48] = hi;
        let b = member(&text);
        assert!(KernelWindow::new(&[(0, &a), (128, &b)]).is_err());
        assert!(KernelWindow::new(&[(0, &b), (128, &a)]).is_err());
    }
    // A LOOP and a memory half may have those bits as data.
    for (lo, hi) in [
        (0x22 << 2, jump | 1),
        (1, jump | 3),
        (jump | 3, 1),
        (0, jump),
    ] {
        let mut text = [0; 32];
        text[0] = lo;
        text[16] = hi;
        assert!(!scan::has_absolute_jump(&text));
    }
}

// Exercise synthetic lookup text offline only.
#[test]
fn mixed_vlm_slot_requires_h6_and_preserves_the_individual_abi() {
    let plain = addon();
    let mut lut = [0; 32];
    lut[..16].copy_from_slice(&(0x2fu128 << 45).to_le_bytes());
    let lut = member(&lut);
    assert!(lut.needs_h6());
    let (owned, code, views) = allocations();
    for (first, last) in [(&plain, &lut), (&lut, &plain)] {
        assert!(KernelWindow::new(&[(0, first), (32640, last)]).is_err());
        let layout = KernelWindow::extended(&[(0, first), (32640, last)]).unwrap();
        let bound = |k: &Authenticated<'_>| {
            let m = layout.entry(k).unwrap();
            assert!(m.needs_h6());
            assert_eq!(m.small_vlm(), k.small_vlm());
            assert!(matches!(
                m.launch(&owned, code, &views, &[BIAS], SPACE, Cache::Prefetch),
                Err(Error::Sync)
            ));
            let launch = m
                .bind(&owned, code, &views, &[BIAS], SPACE, Cache::Prefetch)
                .unwrap();
            assert_eq!(launch.small_vlm(), k.small_vlm());
            assert!(launch.needs_h6());
            let orig = k
                .bind(&owned, code, &views, &[BIAS], SPACE, Cache::Prefetch)
                .unwrap();
            assert_eq!(launch.program()[..38], orig.program()[..38]);
            assert_eq!(launch.program()[39..], orig.program()[39..]);
            launch
        };
        let head = bound(first);
        let tail = bound(last);
        assert_eq!(head.digest, tail.digest);
        assert_eq!(tail.program_after(&head).unwrap(), tail.program()[36..]);
        assert_eq!(head.program_after(&tail).unwrap(), head.program()[36..]);
        assert_eq!(tail.program()[38], (code.address() + 32640) as u32);
    }
}

#[test]
fn full_window_ends_and_fetch_commands() {
    let (owned, code, views) = allocations();
    let a = addon();
    let b = member(&[0; 128]);
    for offset in [32640u32, 32768, 32896, 49152, 65408] {
        let layout = [(0, &a), (offset, &b)];
        let k = KernelWindow::extended(&layout).unwrap();
        let x = k.entry(&a).unwrap();
        let y = k.entry(&b).unwrap();
        assert_eq!(x.image().len(), 65536);
        assert_eq!(
            k.entry(&a).unwrap().digest(),
            sha384(&x.image()[..offset as usize + 128])
        );
        assert_eq!(x.image(), y.image());
        let make = |k: &Authenticated<'_>| {
            k.launch(&owned, code, &views, &[BIAS], SPACE, Cache::Prefetch)
                .unwrap()
        };
        let first = make(&x);
        let second = make(&y);
        assert_eq!(first.program()[..36], second.program()[..36]);
        assert_eq!(first.program()[30], if offset == 32640 { 32 } else { 16 });
        assert_eq!(first.program()[26], code.address() as u32);
        assert_eq!(second.program()[38], code.address() as u32 + offset);
        assert_eq!(
            second.program_after(&first).unwrap(),
            second.program()[36..]
        );
        assert_eq!(first.program_after(&second).unwrap(), first.program()[36..]);
        assert_eq!(KernelWindow::new(&layout).is_ok(), offset == 32640);
    }
    for offset in [65409, 65536, 0xffff_ff80] {
        assert!(KernelWindow::extended(&[(0, &a), (offset, &b)]).is_err());
    }
    let big = member(&[0; 160]);
    assert!(KernelWindow::extended(&[(0, &a), (65408, &big)]).is_err());
}

#[test]
fn worker_coverage_never_crosses_a_window_or_a_list() {
    let (owned, code, views) = allocations();
    let a = addon();
    let b = member(&[0; 64]);
    let c = member(&[0; 96]);
    let make = |k: &Authenticated<'_>, slot: Span, n: u32, first_tpc, cache| {
        let mut space = SPACE;
        space.first_tpc = first_tpc;
        space.box_size[1] = 376u32.div_ceil(n);
        k.launch(&owned, slot, &views, &[BIAS], space, cache)
            .unwrap()
    };
    let other = owned[0].subspan(KERNEL_BYTES * 5, KERNEL_BYTES).unwrap();
    for conservative in [false, true] {
        let w = KernelWindow::new(&[(0, &a), (128, &b), (384, &c)]).unwrap();
        let w = if conservative {
            w.with_growth_prefetch()
        } else {
            w
        };
        let normal =
            |k: &Authenticated<'_>, n: u32| make(&w.entry(k).unwrap(), code, n, 0, Cache::Prefetch);
        let a8 = normal(&a, 8);
        let a2 = normal(&a, 2);
        let b1 = normal(&b, 1);
        let b8 = normal(&b, 8);
        let c8 = normal(&c, 8);
        let c1 = normal(&c, 1);
        let append = |jobs: &[&Launch]| {
            let mut seq = LaunchSequence::default();
            let mut step = Vec::new();
            for t in jobs {
                step.clear();
                seq.append(t, &mut step)?;
            }
            Ok::<_, Error>(step)
        };
        let expected = if conservative { 0 } else { 36 };
        assert_eq!(append(&[&a8, &b1, &c8]).unwrap(), c8.program()[expected..]);
        assert_eq!(
            append(&[&a8, &b1, &c1, &a8]).unwrap(),
            a8.program()[expected..]
        );
        assert_eq!(append(&[&a2, &b1, &c8]).unwrap(), c8.program());
        assert_eq!(append(&[&b1, &c8]).unwrap(), c8.program());
        assert_eq!(append(&[&a8, &b1, &b8]), Err(Error::Job));
        let invalid = make(&w.entry(&c).unwrap(), code, 8, 0, Cache::Resident);
        assert_eq!(append(&[&a8, &b1, &invalid]), Err(Error::Job));
        for gap in [
            make(&b, code, 1, 0, Cache::Prefetch),
            make(&w.entry(&b).unwrap(), other, 1, 0, Cache::Prefetch),
        ] {
            assert_eq!(append(&[&a8, &gap, &b1, &c8]).unwrap(), c8.program());
        }
        let rotate = |k, n| make(&w.entry(k).unwrap(), code, n, 1, Cache::Prefetch);
        let shifted = rotate(&c, 8);
        assert_eq!(append(&[&a8, &b1, &shifted]), Err(Error::Job));
        assert_eq!(
            append(&[&rotate(&a, 8), &rotate(&b, 1), &shifted]).unwrap(),
            shifted.program()
        );
    }
}

#[test]
fn pack_validates_the_profile_and_preserves_unshared_code() {
    use WindowPacking::*;
    let a = member(&[0; 32]);
    let b = member(&[0; 160]);
    let c = member(&[0; 256]);
    let k = [&a, &b, &c];
    let seq = [(0, 8), (1, 1), (0, 8), (1, 2)];
    let layout = KernelWindow::pack(&k, &[&seq, &[(2, 1)]], Uniform32).unwrap();
    assert_eq!(layout.len(), 1);
    let (ids, w) = &layout[0];
    assert_eq!(*ids, [0, 1]);
    let first = w.entry(&a).unwrap();
    assert_eq!(first.image(), w.entry(&b).unwrap().image());
    let (owned, code, views) = allocations();
    let work = w
        .entry(&b)
        .unwrap()
        .launch(&owned, code, &views, &[BIAS], SPACE, Cache::Prefetch)
        .unwrap();
    assert_eq!(work.program()[38], code.address() as u32 + 128);
    assert!(w.entry(&c).is_err());
    assert!(KernelWindow::pack(&[&first, &b], &[&seq], Mixed64).is_err());
    assert!(KernelWindow::pack(&[&a, &a], &[&seq], Mixed64).is_err());
    assert!(KernelWindow::pack(&[], &[&seq], Uniform32).is_err());
    assert!(KernelWindow::pack(&k, &[], Uniform32).is_err());
    for row in [&[][..], &[(3, 1)], &[(0, 0)], &[(1, 25)]] {
        assert!(KernelWindow::pack(&k, &[row], Uniform32).is_err());
    }
    // Neither a list boundary nor growth beyond known coverage saves a fetch.
    assert!(
        KernelWindow::pack(&k, &[&[(0, 1), (1, 2)], &[(0, 1)]], Uniform32)
            .unwrap()
            .is_empty()
    );
}

#[test]
fn mixed_mode_and_full_width_are_explicit_costs() {
    use WindowPacking::*;
    let mut lut = [0; 32];
    lut[..16].copy_from_slice(&(0x2fu128 << 45).to_le_bytes());
    let lut = member(&lut);
    let plain = member(&[0; 32]);
    let wide = member(&[0; 32768]);
    let visits = &[(0, 24), (1, 1), (0, 24)];
    let plan = |a, b, visits, policy| KernelWindow::pack(&[a, b], &[visits], policy).unwrap();
    assert!(plan(&lut, &plain, visits, Uniform32).is_empty());
    let group = plan(&lut, &plain, visits, Mixed32);
    let ordinary = group[0].1.entry(&plain).unwrap();
    assert!(ordinary.needs_h6() && !ordinary.small_vlm());
    assert!(plan(&wide, &plain, visits, Mixed32).is_empty());
    let group = plan(&wide, &plain, visits, Mixed64);
    let (owned, code, views) = allocations();
    let work = group[0]
        .1
        .entry(&plain)
        .unwrap()
        .launch(&owned, code, &views, &[BIAS], SPACE, Cache::Prefetch)
        .unwrap();
    assert_eq!(work.program()[30], 16);
    // A hot single use in repeated other lists would also get the
    // expensive full fetch. Count it before merging.
    let only = &[(1, 24)];
    assert!(
        KernelWindow::pack(&[&wide, &plain], &[visits, only, only], Mixed64)
            .unwrap()
            .is_empty()
    );
    let forced = member(&[0; 64]).with_full_prefetch();
    assert!(plan(&lut, &forced, visits, Mixed32).is_empty());
}

#[test]
fn packing_keeps_nonrelocatable_text_separate_and_checks_padded_ends() {
    use WindowPacking::*;
    let mut j = [0; 32];
    j[0] = 0x25 << 2;
    let j = member(&j);
    let a = member(&[0; 32]);
    let b = member(&[0; 32640]);
    let c = member(&[0; 32768]);
    let d = member(&[0; 64]);
    let profile = &[(0, 24), (1, 8), (2, 1), (1, 12), (0, 8)];
    let groups = KernelWindow::pack(&[&j, &a, &b], &[profile], Uniform32).unwrap();
    assert_eq!(groups.len(), 1);
    assert_eq!(groups[0].0, [1, 2]);
    assert_eq!(groups[0].1.offset_of(&b).unwrap(), 128);
    assert!(groups[0].1.offset_of(&j).is_err());
    let calls = &[(0, 24), (1, 1), (0, 16)];
    assert!(
        KernelWindow::pack(&[&a, &c], &[calls], Mixed32)
            .unwrap()
            .is_empty()
    );
    let two = &[(2, 24), (3, 1), (2, 16)];
    let groups = KernelWindow::pack(&[&a, &b, &c, &d], &[calls, two], Mixed64).unwrap();
    assert_eq!(groups.len(), 2);
    assert_eq!(groups[0].0, [0, 1]);
    assert_eq!(groups[1].0, [2, 3]);
    let exact = member(&[0; 32896]);
    let group = KernelWindow::pack(&[&b, &exact], &[calls], Mixed64).unwrap();
    let last = &group[0].1;
    assert_eq!(last.offset_of(&exact).unwrap(), 32640);
    assert_eq!(last.entry(&exact).unwrap().image().len(), 65536);
    assert!(
        KernelWindow::pack(&[&c, &exact], &[calls], Mixed64)
            .unwrap()
            .is_empty()
    );
    // Two half fetches cost the same number of bytes as a single full one.
    assert!(
        KernelWindow::pack(&[&c, &a], &[&calls[..2]], Mixed64)
            .unwrap()
            .is_empty()
    );
}

#[test]
fn profile_fetches_match_the_encoder_after_actual_cuts() {
    let (owned, _, views) = allocations();
    let a = member(&[0; 32]);
    let b = member(&[0; 64]);
    let c = member(&[0; 96]);
    let inputs = [&a, &b, &c];
    let train = &[(0, 8), (1, 1), (2, 8), (0, 1), (1, 24), (2, 3)];
    let groups = KernelWindow::pack(&inputs, &[train], WindowPacking::Uniform32).unwrap();
    assert_eq!(groups.len(), 1);
    assert_eq!(groups[0].0, [0, 1, 2]);
    let w = &groups[0].1;
    let shared = inputs.map(|k| w.entry(k).unwrap());
    let mut rng = 3u32;
    for _ in 0..64 {
        let mut cases = vec![(0, 8), (1, 1), (1, 8), (1, 1), (2, 8)];
        for _ in 0..35 {
            rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
            cases.push((
                (rng >> 16) as usize % 3,
                [1, 2, 3, 4, 8, 12, 24][rng as usize % 7],
            ));
        }
        for slots in [[0, 1, 2], [0, 0, 0]] {
            let launches = cases
                .iter()
                .map(|&(id, n)| {
                    let kernel = if slots[1] == 0 {
                        &shared[id]
                    } else {
                        inputs[id]
                    };
                    let span = owned[0]
                        .subspan((slots[id] as u64 + 4) * KERNEL_BYTES, KERNEL_BYTES)
                        .unwrap();
                    let mut space = SPACE;
                    space.box_size[1] = 376u32.div_ceil(n);
                    kernel
                        .launch(&owned, span, &views, &[BIAS], space, Cache::Prefetch)
                        .unwrap()
                })
                .collect::<Vec<_>>();
            let mut sequence = LaunchSequence::default();
            let mut issued = 0;
            for (i, t) in launches.iter().enumerate() {
                if i > 0 && t.requires_fresh_list(&launches[i - 1]) {
                    sequence = LaunchSequence::default();
                }
                let mut words = Vec::new();
                sequence.append(t, &mut words).unwrap();
                issued += usize::from(words.starts_with(&t.program()[..36]));
            }
            assert_eq!(KernelWindow::profile_loads(&cases, &slots), issued);
        }
    }
}
