// SPDX-License-Identifier: MIT OR Apache-2.0
//! Timed host submissions with resident command pages and disjoint data.
//! Sequential runs pay for two doorbells and waits, paired runs pay for one.
//! These durations alone cannot distinguish engine concurrency from host savings.

use super::*;
use crate::tpc::{self, COPY_BYTES, KERNEL_BYTES};
use g2cf_mme_desc::TILE_ROWS;

const FIRST: u64 = MME_PAGES;
const STEADY: u64 = FIRST + 1;
const GUARDED: u64 = COPY_BYTES + 2 * PAGE;
const SAMPLES: usize = 9;
const REPEATS: [u32; 2] = [1, 8];

// Store complete submission durations in microseconds. Take signed
// differences before computing medians so each comparison stays matched.
#[derive(Clone, Copy, Default)]
struct Trial {
    mme: f64,
    tpc: f64,
    paired: f64,
    gap: f64,
}

impl Trial {
    fn serial(self) -> f64 {
        self.mme + self.tpc
    }

    fn savings(self) -> f64 {
        self.serial() - self.paired
    }
}

type Trials = [[Trial; 2]; SAMPLES];

fn median(mut values: [f64; SAMPLES]) -> f64 {
    values.sort_unstable_by(f64::total_cmp);
    values[SAMPLES / 2]
}

fn marginal(trials: &Trials, metric: fn(Trial) -> f64) -> f64 {
    median(
        trials
            .map(|[one, eight]| (metric(eight) - metric(one)) / f64::from(REPEATS[1] - REPEATS[0])),
    )
}

fn report_trials(trials: &Trials) {
    let report = |label: &str, measure: &dyn Fn(fn(Trial) -> f64) -> f64| {
        println!(
            "{label} n={SAMPLES} host median us/iteration MME={:.3} TPC={:.3} sequential={:.3} paired={:.3} savings_excl_gap={:.3} savings_incl_gap={:.3}",
            measure(|t| t.mme),
            measure(|t| t.tpc),
            measure(Trial::serial),
            measure(|t| t.paired),
            measure(Trial::savings),
            measure(|t| t.savings() + t.gap),
        );
    };
    for (i, repeats) in REPEATS.into_iter().enumerate() {
        report(&format!("R={repeats}"), &|metric| {
            median(trials.map(|t| metric(t[i]))) / f64::from(repeats)
        });
        let gaps = trials.map(|t| t[i].gap);
        println!(
            "R={repeats} serial host gap lower bound on idle us/batch min={:.3} median={:.3}",
            gaps.into_iter().fold(f64::INFINITY, f64::min),
            median(gaps),
        );
    }
    report("marginal (R8-R1)/7", &|metric| marginal(trials, metric));
}

struct CopyBuffers {
    src: Span,
    dst: Span,
    code: Span,
}

impl CopyBuffers {
    fn new(hbm: Span, shared: Span) -> Result<Self> {
        if hbm.address() < shared.address() + shared.bytes()
            && shared.address() < hbm.address() + hbm.bytes()
        {
            return Err("overlapping HBM pools".into());
        }
        let mut arena = Arena::hbm(shared.address(), shared.bytes())?;
        arena.persistent((STEADY + 1) * PAGE, PAGE)?;
        let code = arena.persistent(KERNEL_BYTES, KERNEL_BYTES)?;
        Ok(Self {
            src: hbm.subspan(0, GUARDED)?,
            dst: hbm.subspan(GUARDED, GUARDED)?,
            code,
        })
    }
}

fn source_image() -> Vec<u8> {
    // Source guards differ from destination guards so an extra load/store
    // in either direction is visible. All lanes are normal, nonzero BF16.
    let mut image = vec![0x5a; GUARDED as usize];
    let mut seed = 0x91d3_47efu32;
    for lane in image[PAGE as usize..(PAGE + COPY_BYTES) as usize].chunks_mut(2) {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        lane.copy_from_slice(&(0x3f00 | (seed as u16 & 0x807f)).to_le_bytes());
    }
    image
}

fn check_copy(source: &[u8], actual: &[u8]) -> Result<()> {
    let start = PAGE as usize;
    let end = start + COPY_BYTES as usize;
    if source.len() != GUARDED as usize || actual.len() != source.len() {
        return Err("TPC readback size mismatch".into());
    }
    if actual[..start]
        .iter()
        .chain(&actual[end..])
        .any(|&b| b != POISON)
    {
        return Err("TPC destination guard changed".into());
    }
    if let Some(i) = source[start..end]
        .iter()
        .zip(&actual[start..end])
        .position(|(a, b)| a != b)
    {
        return Err(format!(
            "TPC copy byte {i} got {:#04x}, expected {:#04x}",
            actual[start + i],
            source[start + i]
        )
        .into());
    }
    Ok(())
}

impl Session {
    pub(in crate::runtime) fn overlap(&mut self, kernel: &[u8]) -> Result<()> {
        if self.compute.state.sos_num <= REPEATS[1] {
            return Err("insufficient completion depth for eight repeats".into());
        }
        let copy = CopyBuffers::new(self.hbm, self.shared_span()?)?;
        let src = copy.src.subspan(PAGE, COPY_BYTES)?.address();
        let dst = copy.dst.subspan(PAGE, COPY_BYTES)?.address();
        let code = copy.code.address();
        let first = tpc::first_copy_program(src, dst, code)?;
        let steady = tpc::copy_program(src, dst, code)?;
        self.upload(copy.code, kernel)?;
        if self.download(copy.code)? != kernel {
            return Err("TPC kernel readback mismatch".into());
        }
        let mut prepare = |page, program: &[u32]| {
            self.put_page(
                page,
                Group::Tpc,
                program,
                &tpc::copy_context(),
                &packets::tpc_ecb(std::mem::size_of_val(program) as u32)?,
            )
        };
        let warm = prepare(FIRST, &first)?;
        let tpc = prepare(STEADY, &steady)?;
        let source = source_image();
        let blank = vec![POISON; GUARDED as usize];
        self.upload(copy.src, &source)?;
        for (label, job) in [("prefetch", warm), ("steady", tpc)] {
            self.upload(copy.dst, &blank)?;
            eprintln!("checking TPC {label} copy, {COPY_BYTES} bytes");
            let t = self.execute(&[job])?;
            check_copy(&source, &self.download(copy.dst)?)?;
            println!(
                "PASS TPC {label} copy exact + guards, {:.3} us submit+drain",
                t.drained.as_secs_f64() * 1e6
            );
        }

        let gold = Golden::new(Input::Bf16);
        let m = Matrices::new(self.sram, &gold)?;
        self.upload(m.a, &gold.a)?;
        self.upload(m.b, &gold.b)?;
        let jobs = self.prepare_mme(&m, TILE_ROWS, Input::Bf16)?;
        let &[mme] = jobs.as_slice() else {
            return Err("expected one resident MME tile".into());
        };
        let poison = vec![POISON; m.guarded.bytes() as usize];
        // Validate one single-engine job and one pair before batching.
        for jobs in [&[mme][..], &[mme, tpc][..]] {
            self.upload(m.guarded, &poison)?;
            self.upload(copy.dst, &blank)?;
            self.execute(jobs)?;
            m.check(TILE_ROWS, &gold, &self.download(m.guarded)?)?;
            let output = self.download(copy.dst)?;
            if jobs.len() == 2 {
                check_copy(&source, &output)?;
            } else if output != blank {
                return Err("MME modified the TPC destination".into());
            }
        }
        println!("PASS single and paired SRAM BF16 M={TILE_ROWS} + HBM TPC exact + guards");

        let us = |time: Duration| time.as_secs_f64() * 1e6;
        let mut trials = [[Trial::default(); 2]; SAMPLES];
        let mut doorbells = Vec::with_capacity(6 * SAMPLES);
        for (i, trial) in trials.iter_mut().enumerate() {
            // Alternate batch order and pairing order. Use fresh outputs
            // for each independent execution, outside the measured windows.
            for index in [i % 2, 1 - i % 2] {
                let repeats = REPEATS[index];
                let sample = &mut trial[index];
                let paired_first = (i + index) % 2 == 0;
                for together in [paired_first, !paired_first] {
                    self.upload(m.guarded, &poison)?;
                    self.upload(copy.dst, &blank)?;
                    if together {
                        let both = self.execute_batch(&[mme, tpc], repeats)?;
                        doorbells.push(both.doorbell);
                        sample.paired = us(both.drained);
                    } else {
                        let a = self.execute_batch(&[mme], repeats)?;
                        let b = self.execute_batch(&[tpc], repeats)?;
                        doorbells.extend([a.doorbell, b.doorbell]);
                        sample.mme = us(a.drained);
                        sample.tpc = us(b.drained);
                        // The MME has drained by a.completed. No TPC work
                        // can start before the next submission begins.
                        let gap = b
                            .submitted
                            .checked_duration_since(a.completed)
                            .ok_or("nonmonotonic serial submission timestamps")?;
                        sample.gap = us(gap);
                    }
                    m.check(TILE_ROWS, &gold, &self.download(m.guarded)?)?;
                    check_copy(&source, &self.download(copy.dst)?)?;
                }
            }
        }
        if self.download(copy.src)? != source || self.download(copy.code)? != kernel {
            return Err("TPC source, guards or kernel changed".into());
        }
        report_distribution("SCAL batch doorbell", doorbells);
        report_trials(&trials);
        println!(
            "PASS exact + guards, compute CG={}",
            self.compute.state.current_value
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn marginal_savings_keep_signed_matched_differences() {
        let trials = std::array::from_fn(|i| {
            let (serial, paired) = [(100., 10.), (200., 300.), (300., 310.)][i % 3];
            let one = Trial {
                mme: 6.,
                tpc: 4.,
                paired: 10.,
                gap: 1.,
            };
            let eight = Trial {
                mme: serial - 4.,
                tpc: 4.,
                paired,
                gap: 4.5,
            };
            [one, eight]
        });
        // Marginal savings are 90/7, -100/7 and -10/7 in each triplet.
        // Subtracting independent medians would incorrectly produce -100/7.
        assert_eq!(marginal(&trials, Trial::savings), -10. / 7.);
        assert_eq!(marginal(&trials, |t| t.savings() + t.gap), -6.5 / 7.);
    }

    #[test]
    fn command_pages_and_prefetch_window_fit() {
        let base = 0x1001_6000_5000_1000;
        let shared = Arena::hbm(base, 1 << 20).unwrap().backing();
        let hbm = Arena::hbm(base + (1 << 24), 2 * GUARDED).unwrap().backing();
        let layout = CopyBuffers::new(hbm, shared).unwrap();
        assert_eq!(layout.code.address() % KERNEL_BYTES, 0);
        assert!(layout.code.address() >= base + (STEADY + 1) * PAGE);
        assert!(shared.contains(layout.code));
        assert_eq!(layout.src.address() + GUARDED, layout.dst.address());
        assert!(CopyBuffers::new(hbm, hbm).is_err());
        assert!(CopyBuffers::new(hbm.subspan(0, 2 * GUARDED - 1).unwrap(), shared).is_err());
        assert!(CopyBuffers::new(hbm, shared.subspan(0, KERNEL_BYTES).unwrap()).is_err());
    }

    #[test]
    fn stale_copy_and_both_guard_corruptions_fail() {
        let src = source_image();
        let mut dst = vec![POISON; GUARDED as usize];
        assert!(check_copy(&src, &dst).is_err());
        let body = PAGE as usize..(PAGE + COPY_BYTES) as usize;
        dst[body.clone()].copy_from_slice(&src[body.clone()]);
        check_copy(&src, &dst).unwrap();
        for i in [body.start - 1, body.start, body.end - 1, body.end] {
            dst[i] ^= 1;
            assert!(check_copy(&src, &dst).is_err());
            dst[i] ^= 1;
        }
    }
}
