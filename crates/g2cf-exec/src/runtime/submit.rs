// SPDX-License-Identifier: MIT OR Apache-2.0
//! Each call either fails before publishing the PI or waits for its target.
//! No second producer and at most one outstanding CCB per context.

use super::*;
use crate::packets::{Ccb, Completion, Direction, Job, Transfer};
use std::sync::atomic::{Ordering, fence};
use std::time::{Duration, Instant};

#[derive(Clone, Copy)]
pub(super) struct Timing {
    pub submitted: Instant,
    pub completed: Instant,
    pub doorbell: Duration,
    pub drained: Duration,
}

// TODO(rusty-bends-overhaul): Leave a fetch quantum free and wrap only at the ring boundary.
fn ring_parts(pi: u32, bytes: usize, quantum: u32) -> Result<(usize, usize, u32)> {
    if bytes == 0
        || !quantum.is_power_of_two()
        || quantum > 256
        || bytes > CCB as usize - 256
        || !bytes.is_multiple_of(quantum as usize)
        || !pi.is_multiple_of(quantum)
    {
        return Err("invalid CCB length or PI".into());
    }
    let offset = pi as usize % CCB as usize;
    let first = (CCB as usize - offset).min(bytes);
    Ok((offset, first, pi.wrapping_add(bytes as u32)))
}

impl Port {
    pub(super) fn builder(&self) -> Result<Ccb> {
        Ok(Ccb::new(
            self.info.current_pi,
            self.info.command_alignment,
            self.info.submission_alignment,
        )?)
    }

    pub(super) fn completion(&self) -> Completion {
        Completion {
            index: self.state.index_in_scheduler,
            tdr: self.state.tdr_enabled != 0,
            force_order_inc: if self.state.force_order != 0 {
                self.state.force_order_inc_value
            } else {
                0
            },
        }
    }

    pub(super) fn submit(&mut self, dev: &Device, ccb: Ccb, increments: u32) -> Result<Timing> {
        let words = ccb.finish()?;
        let bytes = std::mem::size_of_val(words.as_slice());
        let align = self.info.submission_alignment;
        let (offset, first, next) = ring_parts(self.info.current_pi, bytes, align)?;
        let target = self
            .state
            .current_value
            .checked_add(increments.into())
            .ok_or("CG wrap")?;
        if increments == 0 || self.ring.bytes != CCB {
            return Err("invalid submission".into());
        }
        // SAFETY: Linux x86_64 is little endian. The bound host allocation is
        // at least CCB bytes. No earlier PI is outstanding and neither source
        // slice aliases the pinned destination.
        let ring = self.ring.info.host_address.cast::<u8>();
        let src = words.as_ptr().cast::<u8>();
        unsafe {
            ptr::copy_nonoverlapping(src, ring.add(offset), first);
            ptr::copy_nonoverlapping(src.add(first), ring, bytes - first);
        }
        fence(Ordering::SeqCst);
        let api = &dev.api;
        let start = Instant::now();
        // SAFETY: stream, alignment, CCB and CG are bound to the same scheduler.
        let status = unsafe { (api.scal_stream_submit)(self.stream, next, align) };
        let doorbell = start.elapsed();
        check("scal_stream_submit", status)?;
        self.info.current_pi = next;
        // Never destroy DMA mappings on a timeout. Keep the lease and all
        // backing allocations until the same CG actually reaches the target.
        let mut late = None;
        let mut current = CompletionGroupInfoV3::default();
        loop {
            // SAFETY: the CG remains live and the output is full sized. The
            // timeout is in microseconds and lets the operator inspect stalls.
            let (wait, read) = unsafe {
                let wait = (api.scal_completion_group_wait)(self.cg, target, 2_000_000);
                (
                    wait,
                    (api.scal_completion_group_get_infoV3)(self.cg, &mut current),
                )
            };
            if read == 0 && current.current_value >= target {
                if wait != 0 {
                    late = Some(wait);
                }
                break;
            }
            if late.is_none() {
                late = Some(wait);
                eprintln!(
                    "SCAL drain pending stream={} PI={next} wait={wait} info={read} counter={} target={target} tdr={}. Retaining mappings and lease.",
                    self.info.index, current.current_value, current.tdr_value
                );
                let _ = std::process::Command::new("hl-smi").status();
            }
            std::thread::sleep(Duration::from_millis(100));
        }
        let completed = Instant::now();
        let drained = completed.duration_since(start);
        fence(Ordering::SeqCst);
        self.state = current;
        if current.current_value != target || late.is_some() {
            return Err(format!(
                "late or unexpected CG completion at {}, requested {target}, wait {late:?}",
                current.current_value
            )
            .into());
        }
        Ok(Timing {
            submitted: start,
            completed,
            doorbell,
            drained,
        })
    }

    fn copy(&mut self, dev: &Device, dir: Direction, transfer: Transfer) -> Result<Timing> {
        let mut ccb = self.builder()?;
        ccb.pdma(dir, self.completion(), &[transfer])?;
        self.submit(dev, ccb, 1)
    }
}

impl Session {
    pub(super) fn shared_span(&self) -> Result<Span> {
        Ok(Arena::hbm(self.shared.info.device_address, self.shared.bytes)?.backing())
    }

    fn owned(&self, span: Span) -> Result<()> {
        if self.sram.contains(span)
            || self.hbm.contains(span)
            || self.hbm_segments.iter().any(|s| s.contains(span))
            || self.shared_span()?.contains(span)
        {
            Ok(())
        } else {
            Err("DMA outside the current context".into())
        }
    }

    pub(super) fn upload(&mut self, dst: Span, src: &[u8]) -> Result<()> {
        self.owned(dst)?;
        if dst.bytes() != src.len() as u64 {
            return Err("upload size mismatch".into());
        }
        for (i, part) in src.chunks(STAGING as usize).enumerate() {
            let target = dst.subspan(i as u64 * STAGING, part.len() as u64)?;
            // SAFETY: part fits the isolated pinned staging allocation, and
            // reuse occurs only after the previous completion.
            unsafe {
                ptr::copy_nonoverlapping(
                    part.as_ptr(),
                    self.staging.info.host_address.cast(),
                    part.len(),
                );
            }
            self.tx.copy(
                &self.dev,
                Direction::HostToDevice,
                Transfer {
                    src: self.staging.info.device_address,
                    dst: target.address(),
                    bytes: part.len() as u32,
                },
            )?;
        }
        Ok(())
    }

    pub(super) fn download(&mut self, src: Span) -> Result<Vec<u8>> {
        self.owned(src)?;
        let len = usize::try_from(src.bytes()).map_err(|_| "download size overflow")?;
        let mut result = vec![0; len];
        for (i, part) in result.chunks_mut(STAGING as usize).enumerate() {
            let source = src.subspan(i as u64 * STAGING, part.len() as u64)?;
            // Poison host memory so a missing D2H cannot pass after H2D.
            // SAFETY: part never exceeds the allocated mapped staging size.
            unsafe {
                ptr::write_bytes(
                    self.staging.info.host_address.cast::<u8>(),
                    0xd3,
                    part.len(),
                );
            }
            self.rx.copy(
                &self.dev,
                Direction::DeviceToHost,
                Transfer {
                    src: source.address(),
                    dst: self.staging.info.device_address,
                    bytes: part.len() as u32,
                },
            )?;
            // SAFETY: DMA completion and the CPU fence precede this read.
            unsafe {
                ptr::copy_nonoverlapping(
                    self.staging.info.host_address.cast(),
                    part.as_mut_ptr(),
                    part.len(),
                );
            }
        }
        Ok(result)
    }

    pub(super) fn execute(&mut self, jobs: &[Job]) -> Result<Timing> {
        self.execute_batch(jobs, 1)
    }

    pub(super) fn execute_batch(&mut self, jobs: &[Job], repeats: u32) -> Result<Timing> {
        // TODO(rusty-bends-overhaul): Only publish our own checked command pages,
        // never consume the complete CG credit window in a single submission.
        if !(1..=8).contains(&repeats)
            || repeats >= self.compute.state.sos_num
            || self.compute.state.force_order != 1
            || self.compute.state.force_order_inc_value != 1
        {
            return Err("unsupported completion ordering or batch size".into());
        }
        let shared = self.shared_span()?;
        for job in jobs {
            let (engines, count) = match job.group {
                crate::packets::Group::Mme => (true, self.mme.num_completions),
                crate::packets::Group::Tpc => (false, self.tpc.num_completions),
            };
            let offset = job
                .program
                .checked_sub(shared.address())
                .ok_or("command below pool")?;
            let page = shared.subspan(offset, 4096)?;
            if offset % 4096 != 0
                || job.context != Some(page.address() + 2048)
                || job.ecb != (page.address() + 2304) as u32
                || job.per_engine != engines
                || job.completions != count
                || (engines && job.program_bytes != 736)
                || job.program_bytes > 2048
            {
                return Err("command page or completion mismatch".into());
            }
        }
        let mut ccb = self.compute.builder()?;
        for _ in 0..repeats {
            ccb.compute(self.compute.info.index, self.compute.completion(), jobs)?;
        }
        self.compute.submit(&self.dev, ccb, repeats)
    }

    pub(super) fn transfers(&mut self) -> Result<()> {
        for (label, span) in [("HBM", self.hbm.subspan(0, 4096)?), ("SRAM", self.sram)] {
            let mut seed = 0xa517_491du32;
            let input: Vec<_> = (0..span.bytes())
                .map(|_| {
                    seed ^= seed << 13;
                    seed ^= seed >> 17;
                    seed ^= seed << 5;
                    seed as u8
                })
                .collect();
            eprintln!("checking {label} transfer, bytes={}", span.bytes());
            let start = Instant::now();
            self.upload(span, &input)?;
            let mid = start.elapsed();
            let output = self.download(span)?;
            let read = start.elapsed() - mid;
            if let Some(i) = input.iter().zip(&output).position(|(a, b)| a != b) {
                return Err(format!(
                    "{label} roundtrip byte {i} got {}, expected {}",
                    output[i], input[i]
                )
                .into());
            }
            println!(
                "PASS {label} {} bytes exact, H2D {:.3} ms D2H {:.3} ms including staging and drains, tx={} rx={}",
                span.bytes(),
                mid.as_secs_f64() * 1e3,
                read.as_secs_f64() * 1e3,
                self.tx.state.current_value,
                self.rx.state.current_value
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn ring_wrap_and_credit() {
        assert_eq!(ring_parts(65532, 12, 4).unwrap(), (65532, 4, 65544));
        assert_eq!(ring_parts(u32::MAX - 3, 8, 4).unwrap(), (65532, 4, 4));
        assert_eq!(ring_parts(0, 256, 256).unwrap(), (0, 256, 256));
        for (pi, n, align) in [
            (0, 0, 4),
            (0, 65536, 4),
            (0, 257, 4),
            (1, 128, 4),
            (0, 128, 0),
        ] {
            assert!(ring_parts(pi, n, align).is_err());
        }
    }
}
