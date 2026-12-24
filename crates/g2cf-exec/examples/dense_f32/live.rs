// SPDX-License-Identifier: MIT OR Apache-2.0
use super::panels::{Case, PAD, Result, SPACE, cases};
use g2cf_exec::{
    packets::dag::{Node, Operation},
    runtime::dag::{DagSession, PreparedDag, ResidentBuffer, StagedKernel},
    tpc::{Authenticated, Cache, IndexSpace, Tensor},
};
use g2cf_mme_desc::DenseF32Batch;

pub(super) fn verify(
    s: &mut DagSession,
    buf: ResidentBuffer,
    expected: &[u8],
    label: &str,
) -> Result<()> {
    let got = s.download_range(buf, 0, expected.len() as u64)?;
    if got != expected {
        let bad = got
            .iter()
            .zip(expected)
            .position(|(a, b)| a != b)
            .unwrap_or(got.len().min(expected.len()));
        let word = bad & !3;
        return Err(format!(
            "{label}: first bad byte {bad}, active index {:?}, got {:02x?}, expected {:02x?}",
            word.checked_sub(PAD).map(|v| v / 4),
            got.get(word..word + 4),
            expected.get(word..word + 4)
        )
        .into());
    }
    Ok(())
}

struct Add<'a> {
    code: StagedKernel,
    auth: &'a Authenticated<'a>,
    stacks: [ResidentBuffer; 3],
}

fn prepare(
    s: &mut DagSession,
    plan: DenseF32Batch,
    split: bool,
    sum: Option<&Add<'_>>,
) -> Result<PreparedDag> {
    let mut nodes = vec![];
    let mut add = |g| {
        nodes.push(Node {
            op: Operation::DenseF32(g),
            after: vec![],
        })
    };
    if split {
        for i in 0..plan.count() {
            let [a, b, c] = plan.member(i).ok_or("missing member")?;
            let bind = if plan.transposes_a() {
                DenseF32Batch::transposed_a
            } else {
                DenseF32Batch::new
            };
            add(bind(1, plan.dimensions(), plan.b_layout(), a, b, c)?);
        }
    } else {
        add(plan);
    }
    let expected = (nodes.len() as u32).div_ceil(64);
    let p = s.prepare_tiled_windows(|b| {
        if let Some(add) = sum {
            let [m, _, n] = plan.dimensions();
            let c = plan.count();
            let grid = [n / 64, m, c, 1, 1];
            let space = IndexSpace {
                base: [0; 5],
                grid,
                box_size: [n / 64, m, c.div_ceil(24), 1, 1],
                first_tpc: 0,
            };
            let tensors = add
                .stacks
                .iter()
                .map(|v| {
                    let stack = v.subspan(PAD as u64, plan.matrix_spans()[2].1)?;
                    Ok(Tensor::dense(stack, &[n, m, c])?)
                })
                .collect::<Result<Vec<_>>>()?;
            let launch = b.tpc_launch(add.code, add.auth, &tensors, &[], space, Cache::Prefetch)?;
            nodes.push(Node {
                op: Operation::Tpc(launch),
                after: vec![],
            });
        }
        let nodes = b.with_tiled_dependencies(nodes)?;
        // Every disjoint writer contributes to the same whole-stack read.
        if sum.is_some()
            && !nodes
                .last()
                .unwrap()
                .after
                .iter()
                .copied()
                .eq(0..nodes.len() - 1)
        {
            return Err("incomplete FP32 fan-in".into());
        }
        Ok(nodes)
    })?;
    s.verify_program(&p)?;
    if p.increments() != expected || p.window_increments() != [expected] {
        return Err("unexpected stock list boundary".into());
    }
    Ok(p)
}

pub fn run(
    s: &mut DagSession,
    mode: &str,
    auth: Option<&Authenticated<'_>>,
    mut progress: impl FnMut(String) -> Result<()>,
) -> Result<()> {
    let timed = matches!(mode, "forward" | "reverse" | "add-forward" | "add-reverse");
    let reversed = matches!(mode, "reverse" | "add-reverse");
    // Also exercise the minimum stack alignment on the full sweep.
    // The pilot and the timed comparison retain page-aligned stacks.
    let align = if mode == "full" {
        s.alloc_hbm_aligned(128, PAD as u64)?;
        128
    } else {
        PAD as u64
    };
    let mut alloc = || s.alloc_hbm_aligned(SPACE, align);
    let buffers = [alloc()?, alloc()?, alloc()?];
    let addresses = buffers.map(|b| b.address() + PAD as u64);
    if mode == "full" && !addresses.iter().all(|x| x % 256 == 128) {
        return Err("expected 128-byte offset within each 256-byte region".into());
    }
    let add = if let Some(auth) = auth {
        let stacks = [buffers[2], alloc()?, alloc()?];
        Some(Add {
            code: s.stage_kernel(auth)?,
            auth,
            stacks,
        })
    } else {
        None
    };
    let pages = s.free_command_pages();
    let mut calls = 0;
    let mut values = 0;
    let mut tests = cases(mode == "pilot");
    if timed {
        tests.retain(|case| {
            use g2cf_mme_desc::BLayout::{Kn, Nk};
            if add.is_some() {
                return case.count == 48 && !case.gram;
            }
            !case.gram
                && matches!(case.count, 48 | 96 | 192)
                && matches!(
                    (case.shape, case.at, case.layout),
                    (
                        [64, 64, 64] | [128, 64, 64] | [64, 64, 128] | [128, 64, 128],
                        false,
                        Kn
                    ) | ([128, 128, 128], _, Kn)
                        | ([64, 128, 64], false, Nk)
                )
        });
        if reversed {
            tests.reverse();
        }
    }
    for (index, case) in tests.into_iter().enumerate() {
        let Case {
            shape: [m, k, n],
            count,
            layout,
            gram,
            at,
        } = case;
        progress(format!("FP32 {m}x{k}x{n} x {count}, case {}", index + 1))?;
        let plan = case.plan(addresses)?;
        let mut programs = vec![prepare(s, plan, false, add.as_ref())?];
        if timed {
            programs.push(prepare(s, plan, true, add.as_ref())?);
        }
        println!(
            "CASE {m} {k} {n} {count} {at} {layout:?} {gram} pages={} {}",
            programs[0].command_pages(),
            programs.last().unwrap().command_pages()
        );
        for pass in 0..2 {
            let panels = case.panels(pass);
            for i in 0..2 {
                s.upload_range(buffers[i], 0, &panels[i])?;
                verify(s, buffers[i], &panels[i], "input upload")?;
            }
            let poison = case.poison(&panels[2]);
            let extra = if let Some(add) = &add {
                let [residual, y] = case.sum(&panels[2], pass);
                let [_, input, output] = add.stacks;
                s.upload_range(input, 0, &residual)?;
                verify(s, input, &residual, "residual upload")?;
                Some((input, output, residual, case.poison(&y), y))
            } else {
                None
            };
            for round in 0..if timed { 32 } else { 1 } {
                let reverse = reversed ^ (round % 2 != 0);
                for pos in 0..programs.len() {
                    let arm = if reverse {
                        programs.len() - pos - 1
                    } else {
                        pos
                    };
                    let p = &programs[arm];
                    s.upload_range(buffers[2], 0, &poison)?;
                    verify(s, buffers[2], &poison, "poison")?;
                    if let Some((_, dst, _, inverted, _)) = &extra {
                        s.upload_range(*dst, 0, inverted)?;
                        verify(s, *dst, inverted, "sum poison")?;
                    }
                    let before = s.completions();
                    let r = s.run(p)?;
                    let wds = if arm == 0 { 1 } else { count as u32 };
                    if r.compute_increments != p.increments()
                        || r.sobs[..2] != p.counters()
                        || r.sobs[2..] != [0; 6]
                        || s.completions()
                            != [before[0] + u64::from(p.increments()), before[1], before[2]]
                        || (r.mme_patched, r.mme_skipped, r.mme_passthrough) != (0, 0, wds)
                    {
                        return Err("unexpected stock completion or engine count".into());
                    }
                    verify(s, buffers[2], &panels[2], "output")?;
                    if let Some((_, dst, _, _, y)) = &extra {
                        verify(s, *dst, y, "sum")?;
                        values += count * m * n;
                    }
                    calls += 1;
                    values += count * m * n;
                    println!(
                        "ROW {m} {k} {n} {count} {at} {layout:?} {gram} {pass} {round} {pos} {arm} {wds} {} {}",
                        r.compute_increments,
                        r.submit_to_drain.as_nanos()
                    );
                }
            }
            if let Some((src, _, residual, _, _)) = &extra {
                verify(s, *src, residual, "residual after run")?;
            }
            for i in 0..2 {
                verify(s, buffers[i], &panels[i], "input after run")?;
            }
        }
        for p in programs {
            s.verify_program(&p)?;
            s.release(p)?;
        }
        if s.free_command_pages() != pages {
            return Err("command pages retained".into());
        }
    }
    println!("CHECKED mode={mode} calls={calls} values={values}");
    Ok(())
}
