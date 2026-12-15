// SPDX-License-Identifier: MIT OR Apache-2.0
//! Check SMALL_VLM changes across entry points in a shared instruction window.
use super::*;
use crate::{runtime::dag::ResidentBuffer, tpc::KernelWindow};

const VLM_SINGLE: IndexSpace = IndexSpace {
    box_size: [1, STREAMS as u32, 1, 1, 1],
    ..VLM_SPACE
};
const SLAB_COLS: usize = 288 * 128;
const SLAB_BYTES: usize = SLAB_COLS * STREAMS * 2;
const SLAB_SLOT: usize = SLAB_BYTES + 2 * GUARD_BYTES;

fn checked_slab(text: &[u8]) -> Result<Authenticated<'_>> {
    let spec = KernelSpec {
        text_sha384: [
            0xea, 0x89, 0xfb, 0xd8, 0xf7, 0x6e, 0xd8, 0xc7, 0xfa, 0xa1, 0x60, 0xa1, 0xa1, 0x28,
            0x61, 0x2b, 0xc0, 0x05, 0x81, 0x59, 0x30, 0x4c, 0x20, 0x99, 0x46, 0xae, 0x06, 0x1f,
            0x29, 0x34, 0x6b, 0xbe, 0xb2, 0xed, 0x17, 0xd8, 0xe8, 0x08, 0x74, 0x9e, 0xe6, 0x66,
            0x09, 0x95, 0xae, 0x8f, 0xce, 0xfe,
        ],
        operands: &[Input(Bf16), Output(Bf16)],
        scalar_words: 0,
        validate: |tensors, scalars, space| {
            if !scalars.is_empty() || tensors.len() != 2 || ![VLM_SPACE, VLM_SINGLE].contains(space)
            {
                return Err(packets::PacketError::Job);
            }
            for t in tensors {
                if *t != Tensor::dense(t.buffer, &[SLAB_COLS as u32, STREAMS as u32])? {
                    return Err(packets::PacketError::Job);
                }
            }
            Ok(())
        },
    };
    let auth = spec.authenticate(Kernel::binary(text)?)?;
    if auth.needs_h6() || auth.small_vlm() {
        return Err("expected table-free VLM kernel".into());
    }
    Ok(auth)
}

fn slab_input(run: usize) -> (Vec<u8>, Vec<u8>) {
    let mut x = vec![POISON; SLAB_SLOT];
    let mut y = x.clone();
    for r in 0..STREAMS {
        for i in 0..288 {
            for lane in 0..128 {
                let value = 0x1000 + ((i * 193 + r * 131 + run * 281 + lane * 11) % 0x6800) as u16;
                let at = |j: usize| GUARD_BYTES + 2 * (r * SLAB_COLS + j * 128 + lane);
                x[at(i)..at(i) + 2].copy_from_slice(&value.to_le_bytes());
                y[at(287 - i)..at(287 - i) + 2].copy_from_slice(&value.to_le_bytes());
            }
        }
    }
    (x, y)
}

/// Place a 72 KiB vector reversal between repeated or distinct H6 lookup inputs.
/// Compare separate images with short and full shared windows.
pub fn dag_vlm_window_test(plain_text: &Path, vlm_text: &Path, table: &Path) -> Result<()> {
    let reversal = fs::read(plain_text)?;
    let lookup = fs::read(vlm_text)?;
    let plain = checked_slab(&reversal)?;
    let special = authenticate_vlm_rmsnorm(&lookup)?;
    if KernelWindow::new(&[(0, &plain), (4096, &special)]).is_ok() {
        return Err("unexpected default admission".into());
    }
    let layouts = [
        KernelWindow::extended(&[(0, &plain), (4096, &special)])?,
        KernelWindow::extended(&[(0, &special), (32768, &plain)])?,
    ];
    let raw = fs::read(table)?;
    let h6 = Coefficients::verify(H6_VERSION, &raw)?;
    let mut s = DagSession::open(DagConfig::default())?;
    let x = s.alloc_hbm(SLAB_SLOT as u64)?;
    let y = s.alloc_hbm(SLAB_SLOT as u64)?;
    let mut look = Vec::new();
    for _ in 0..2 {
        look.push([
            s.alloc_hbm(SLOT as u64)?,
            s.alloc_hbm(SLOT as u64)?,
            s.alloc_hbm(SLOT as u64)?,
        ]);
    }
    let ts = |t: ResidentBuffer, cols: usize| -> Result<Tensor> {
        Ok(Tensor::dense(
            t.subspan(GUARD_BYTES as u64, (2 * cols * STREAMS) as u64)?,
            &[cols as u32, STREAMS as u32],
        )?)
    };
    let mut plans = Vec::new();
    let mut codes = Vec::new();

    for layout in [Some(&layouts[0]), Some(&layouts[1]), None] {
        let (a, b) = match layout {
            Some(w) => (w.entry(&plain)?, w.entry(&special)?),
            None => (checked_slab(&reversal)?, authenticate_vlm_rmsnorm(&lookup)?),
        };
        if a.needs_h6() != layout.is_some() || a.small_vlm() || !b.small_vlm() || !b.needs_h6() {
            return Err("mode mix admission".into());
        }
        let ac = s.stage_kernel(&a)?;
        let bc = if layout.is_some() {
            ac
        } else {
            s.stage_kernel(&b)?
        };
        codes.push((ac, a.image()));
        if layout.is_none() {
            codes.push((bc, b.image()));
        }
        for middle_grid in [VLM_SPACE, VLM_SINGLE] {
            let reverse = |binder: &DagBinder<'_>| {
                binder.tpc_launch(
                    ac,
                    &a,
                    &[ts(x, SLAB_COLS)?, ts(y, SLAB_COLS)?],
                    &[],
                    middle_grid,
                    Cache::Prefetch,
                )
            };
            let bind = |binder: &DagBinder<'_>| -> Result<Vec<Node>> {
                let make = |i: usize| -> Result<_> {
                    let [x, w, y] = look[i];
                    binder.tpc_launch(
                        bc,
                        &b,
                        &[ts(x, K)?, ts(w, K)?, ts(y, K)?],
                        &[EPS.to_bits()],
                        VLM_SPACE,
                        Cache::Prefetch,
                    )
                };
                let mid = reverse(binder)?;
                let lo = make(0)?;
                let hi = make(1)?;
                if !lo.small_vlm() || mid.small_vlm() || !hi.small_vlm() {
                    return Err("launch mode disagreement".into());
                }
                Ok(vec![
                    Node {
                        op: Operation::Tpc(lo),
                        after: vec![],
                    },
                    Node {
                        op: Operation::Tpc(mid),
                        after: vec![0],
                    },
                    Node {
                        op: Operation::Tpc(hi),
                        after: vec![1],
                    },
                ])
            };
            if plans.is_empty() {
                // Even the reversal alone references an image containing a lookup.
                let before = (s.completions(), s.free_command_pages());
                let plain_only = |binder: &DagBinder<'_>| {
                    Ok(vec![Node {
                        op: Operation::Tpc(reverse(binder)?),
                        after: vec![],
                    }])
                };
                if s.prepare_tpc_trains(plain_only).is_ok()
                    || s.prepare_tpc_trains(bind).is_ok()
                    || before != (s.completions(), s.free_command_pages())
                {
                    return Err(
                        "admitted a shared lookup image without H6 or spent resources".into(),
                    );
                }
                s.install_h6(&h6)?;
                let only = s.prepare_tpc_trains(plain_only)?;
                if !only.needs_h6() {
                    return Err("shared H6 requirement lost".into());
                }
                s.release(only)?;
            }
            let p = s.prepare_tpc_trains(bind)?;

            if !p.needs_h6()
                || p.tpc_train_lengths() != [3]
                || p.window_increments() != [1]
                || p.counters() != [0; 2]
            {
                return Err("wrong LUT schedule".into());
            }
            s.verify_program(&p)?;
            plans.push(p);
        }
    }
    if plans.len() != 6 {
        return Err("missing LUT layout or grid".into());
    }
    let calls = RUNS * plans.len();
    // Rotate the first arm on each pass. All six see the same inputs
    // and a newly poisoned output, even when their code address matches.
    let mut stats = VlmStats::default();
    let blank = vec![POISON; SLAB_SLOT];
    for run in 0..RUNS {
        let (data, expected) = slab_input(run);
        let mut results = Vec::new();
        for i in 0..2 {
            // Repeat the same lookup on even runs so a change to
            // previously accessed table lines is visible on return.
            let (a, b) = make_inputs(run * 2 + (run % 2) * i);
            results.push((
                pack_guarded(&a),
                pack_guarded(&b),
                reference_rmsnorm(&a, &b, EPS),
            ));
        }
        let mut reference = None;
        for slot in 0..plans.len() {
            let arm = (run + slot) % plans.len();
            let p = &plans[arm];
            s.upload(x, &data)?;
            s.upload(y, &blank)?;
            for (i, &[a, b, c]) in look.iter().enumerate() {
                s.upload(a, &results[i].0)?;
                s.upload(b, &results[i].1)?;
                s.upload(c, &[POISON; SLOT])?;
            }
            let before = s.completions();
            let rep = s.run(p)?;
            let now = s.completions();
            if now != [before[0] + 1, before[1], before[2]]
                || rep.compute_increments != 1
                || rep.sobs != [0; 8]
            {
                return Err("LUT receipts".into());
            }
            if s.download(x)? != data || s.download(y)? != expected {
                return Err(format!("72 KiB reversal, run={run} arm={arm}").into());
            }
            let mut exact = Vec::new();
            for (&[a, b, c], (ain, bin, want)) in look.iter().zip(&results) {
                let out = s.download(c)?;
                check_guarded_outputs(
                    ain,
                    bin,
                    &s.download(a)?,
                    &s.download(b)?,
                    &out,
                    want,
                    &mut stats,
                )?;
                exact.push(out);
            }
            if run % 2 == 0 && exact[0] != exact[1] {
                return Err(format!("repeated lookup changed, run={run} arm={arm}").into());
            }
            if let Some(control) = &reference {
                if &exact != control {
                    return Err(format!("LUT byte mismatch, run={run} arm={arm}").into());
                }
            } else {
                reference = Some(exact);
            }
        }
    }
    if stats.checked_elements != calls * 2 * ELEMENTS {
        return Err("missing lookup values".into());
    }
    for p in plans {
        s.verify_program(&p)?;
        s.release(p)?;
    }
    if s.free_command_pages() != s.total_command_pages() {
        return Err("unreleased VLM command pages".into());
    }
    for (id, bytes) in codes {
        s.check_kernel_image(id, &bytes)?;
    }
    println!(
        "PASS slab calls={} checked={} max_ulp={} CG={:?}",
        calls,
        stats.checked_elements,
        stats.max_ulp,
        s.completions()
    );
    s.close()
}

#[cfg(test)]
mod slab_validation {
    use super::*;
    #[test]
    fn validate_reversal() {
        for run in 0..RUNS {
            let (x, y) = slab_input(run);
            assert_ne!(x, y);
            for row in 0..STREAMS {
                let r = GUARD_BYTES + row * SLAB_COLS * 2;
                let end = r + SLAB_COLS * 2;
                assert!(
                    x[r..end]
                        .chunks_exact(256)
                        .rev()
                        .eq(y[r..end].chunks_exact(256))
                );
            }
            assert!(
                x[..GUARD_BYTES]
                    .iter()
                    .chain(&x[SLAB_SLOT - GUARD_BYTES..])
                    .all(|&v| v == POISON)
            );
        }
    }
}
