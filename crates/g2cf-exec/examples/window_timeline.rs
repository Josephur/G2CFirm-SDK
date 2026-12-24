// SPDX-License-Identifier: MIT OR Apache-2.0
//! Print synchronous, per-window host intervals. Offline unless --live is explicit.
//! See docs/DIRECT_SCAL_QUEUE_REPLAY.md in the firmware tree for interpretation.
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod demo {
    use g2cf_exec::{
        packets::dag::{Node, Operation},
        runtime::dag::{DagSession, WindowTiming},
    };
    use g2cf_mme_desc::{BLayout, Bf16Matrix, Fp32Gemm, Fp32Matrix};

    type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
    const ROWS: usize = 2100;
    const K: usize = 128;
    const N: usize = 16384;
    // One list holds up to 64 column tiles. All products together need more lists
    // than one completion window holds on the tested machine.
    const PAD: usize = 128;
    const ROW: usize = 4 * N + PAD;
    const SIZES: [usize; 3] = [2 * K * ROWS, 2 * K * N, ROW * ROWS];

    fn nodes([a, b, c]: [u64; 3]) -> Result<Vec<Node>> {
        (0..ROWS)
            .map(|i| {
                let g = Fp32Gemm::new(
                    1,
                    K as u32,
                    N as u32,
                    BLayout::Kn,
                    Bf16Matrix::new(a + (PAD + 2 * K * i) as u64, (2 * K) as u64, K as u32),
                    Bf16Matrix::new(b + PAD as u64, SIZES[1] as u64, N as u32),
                    Fp32Matrix::new(c + (PAD + ROW * i) as u64, (4 * N) as u64, N as u32),
                )?;
                Ok(Node {
                    op: Operation::Fp32(g),
                    after: vec![],
                })
            })
            .collect()
    }

    fn factor(row: usize) -> f32 {
        (row % 251 + 1) as f32
    }

    // Every nonzero factor is exactly representable in BF16. A single
    // nonzero term makes the expected output independent of reduction order.
    fn fixture() -> [Vec<u8>; 3] {
        let [mut a, mut b, mut c] = SIZES.map(|len| vec![0x5c; len + 2 * PAD]);
        a[PAD..PAD + SIZES[0]].fill(0);
        b[PAD..PAD + SIZES[1]].fill(0);
        for i in 0..ROWS {
            a[PAD + 2 * K * i..][..2].copy_from_slice(&factor(i).to_le_bytes()[2..]);
        }
        for j in 0..N {
            let y = (j % 31) as f32 - 15.;
            b[PAD + 2 * j..][..2].copy_from_slice(&y.to_le_bytes()[2..]);
            for i in 0..ROWS {
                let x = factor(i);
                c[PAD + ROW * i + 4 * j..][..4].copy_from_slice(&(x * y).to_le_bytes());
            }
        }
        [a, b, c]
    }

    pub fn offline() -> Result<()> {
        let work = nodes([
            0x1001_6000_0000_0000,
            0x1001_6000_0200_0000,
            0x1001_6000_0400_0000,
        ])?;
        let [_, _, c] = fixture();
        let Operation::Fp32(g) = &work[0].op else {
            unreachable!()
        };
        if work.len() != ROWS
            || ROWS * g.tile_count() as usize <= 64 * 127
            || c[PAD..]
                .chunks_exact(ROW)
                .any(|row| row[4 * N..] != [0x5c; PAD])
        {
            return Err("unexpected fixture layout".into());
        }
        println!(
            "offline products={} tiles_per_product={}",
            work.len(),
            g.tile_count()
        );
        Ok(())
    }

    fn print_windows(mode: &str, times: &[WindowTiming]) {
        for t in times {
            println!(
                "{mode}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                t.program,
                t.window,
                t.dispatches.start,
                t.dispatches.end,
                t.submitted.as_nanos(),
                t.completed.as_nanos(),
                t.doorbell.as_nanos()
            );
        }
    }

    pub fn run(s: &mut DagSession) -> Result<()> {
        let expected = fixture();
        let mut buffers = Vec::new();
        for data in &expected {
            buffers.push(s.alloc_hbm_aligned(data.len() as u64, PAD as u64)?);
        }
        let work = nodes(std::array::from_fn(|i| buffers[i].span().address()))?;
        let p = s.prepare_tiled_windows(|b| b.with_tiled_dependencies(work))?;
        s.verify_program(&p)?;
        let cuts = p.window_increments();
        if cuts.len() < 2 {
            return Err("this completion depth did not force a window boundary".into());
        }
        let free = s.free_command_pages();
        let mut poison = expected[2].clone();
        for row in poison[PAD..].chunks_exact_mut(ROW) {
            for x in &mut row[..4 * N] {
                *x = !*x
            }
        }
        for i in 0..2 {
            s.upload(buffers[i], &expected[i])?;
        }
        let mut observations = Vec::new();
        for marked in [false, true] {
            s.upload(buffers[2], &poison)?;
            // Each arm runs exactly once from the same poisoned output.
            let (times, ranks) = if marked {
                let mut plan = s.prepare_queue_trace(&[&p])?;
                let capture = s.run_queue_timeline(&mut plan);
                let release = s.release_queue_trace(plan);
                let capture = capture?;
                release?;
                (capture.windows, capture.trace.capture.queues.workers.len())
            } else {
                (s.run_window_timeline(&[&p])?.windows, 0)
            };
            if times.len() != cuts.len()
                || !times
                    .iter()
                    .zip(&cuts)
                    .all(|(t, &n)| t.dispatches.len() == n as usize)
                || s.free_command_pages() != free
                || marked != (ranks > 0)
            {
                return Err("different window, marker or allocation counts".into());
            }
            for (i, &buf) in buffers.iter().enumerate() {
                if s.download(buf)? != expected[i] {
                    return Err(
                        format!("data or guard mismatch in buffer {i}, marked={marked}").into(),
                    );
                }
            }
            s.verify_program(&p)?;
            observations.push((times, ranks));
        }
        s.release(p)?;
        println!(
            "mode\tprogram\twindow\tfirst_dispatch\tend_dispatch\tsubmit_ns\tcomplete_ns\tdoorbell_ns"
        );
        for (times, ranks) in observations {
            print_windows(if ranks > 0 { "marked" } else { "original" }, &times);
            println!(
                "# checked {} results and all input and guard bytes, {} ranks",
                N * ROWS,
                ranks
            );
        }
        Ok(())
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use g2cf_exec::runtime::dag::{DagConfig, DagSession};
    let args: Vec<_> = std::env::args().skip(1).collect();
    match args.as_slice() {
        [] => demo::offline(),
        [mode] if mode == "--live" => {
            let mut s = DagSession::open(DagConfig {
                hbm_bytes: 256 << 20,
                shared_bytes: 64 << 20,
            })?;
            let result = demo::run(&mut s);
            let closed = s.close();
            result.and(closed)
        }
        _ => Err("usage: window_timeline [--live]".into()),
    }
}

#[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
fn main() {
    eprintln!("window_timeline requires Linux x86-64");
    std::process::exit(1);
}
