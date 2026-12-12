// SPDX-License-Identifier: MIT OR Apache-2.0
//! Checked independent BF16 products with FP32 output on stock Stage 5.

use super::*;
use crate::arena::CACHE_LINE;
use g2cf_mme_desc::{BLayout, Bf16Matrix, Fp32Batch, Fp32Gemm, Fp32Matrix};

mod fixture;

/// Data placement in the session's private allocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Memory {
    Hbm,
    Sram,
}

/// One independent product. Offsets and strides are in A, B, C order.
#[derive(Debug, Clone, Copy)]
pub struct Fp32Binding {
    /// Logical M, K, N.
    pub dimensions: [u32; 3],
    pub b_layout: BLayout,
    /// Byte offsets from the start of each corresponding buffer.
    pub offsets: [u64; 3],
    /// Physical pitches in elements. Unit column stride.
    pub row_strides: [u32; 3],
}

impl Fp32Binding {
    /// Resolve offsets against complete live buffer ranges, including the
    /// remaining capacity from each base. Inputs may be shared across members.
    pub fn bind(&self, buffers: [Span; 3]) -> Result<Fp32Gemm> {
        let view = |i: usize| -> Result<Span> {
            let offset = self.offsets[i];
            let bytes = buffers[i]
                .bytes()
                .checked_sub(offset)
                .ok_or("batch offset outside buffer")?;
            Ok(buffers[i].subspan(offset, bytes)?)
        };
        let (a, b, c) = (view(0)?, view(1)?, view(2)?);
        let [m, k, n] = self.dimensions;
        let [lda, ldb, ldc] = self.row_strides;
        Ok(Fp32Gemm::new(
            m,
            k,
            n,
            self.b_layout,
            Bf16Matrix::new(a.address(), a.bytes(), lda),
            Bf16Matrix::new(b.address(), b.bytes(), ldb),
            Fp32Matrix::new(c.address(), c.bytes(), ldc),
        )?)
    }
}

/// Host buffers contain little-endian BF16 A and B and initial FP32 C.
/// All members share these allocations, with independent offsets and pitches.
pub struct Fp32Request<'a> {
    pub buffers: [&'a [u8]; 3],
    pub placement: [Memory; 3],
    pub bindings: &'a [Fp32Binding],
    /// Reverse the logical descriptor pair on the two physical engines.
    pub swap_engines: bool,
}

impl Fp32Request<'_> {
    fn place(&self, hbm: Span, sram: Span, commands: Span) -> Result<[Span; 3]> {
        if !Span::disjoint(&[hbm, sram, commands]) {
            return Err("data pools overlap command storage".into());
        }
        let mut h = Arena::hbm(hbm.address(), hbm.bytes())?;
        let mut s = Arena::sram(sram.bytes())?;
        let mut allocate = |i: usize| {
            let arena = match self.placement[i] {
                Memory::Hbm => &mut h,
                Memory::Sram => &mut s,
            };
            arena.persistent(self.buffers[i].len() as u64, CACHE_LINE)
        };
        Ok([allocate(0)?, allocate(1)?, allocate(2)?])
    }
}

/// Acquire a leased stock session, validate the entire batch before upload,
/// drain each paired tile, then return the complete C buffer including gaps.
/// Requires the same environment and exclusive lease as [crate::runtime::geometry].
pub fn fp32_batch(request: &Fp32Request<'_>) -> Result<Vec<u8>> {
    with_session(|s| s.run_fp32(request, false))
}

/// Run the guarded FP32 qualification sweep on an exclusively leased card.
pub fn fp32_sweep() -> Result<()> {
    with_session(fixture::sweep)
}

impl Session {
    fn run_fp32(&mut self, request: &Fp32Request<'_>, verify_inputs: bool) -> Result<Vec<u8>> {
        let buffers = request.place(self.hbm, self.sram, self.shared_span()?)?;
        let plans = request
            .bindings
            .iter()
            .map(|b| b.bind(buffers))
            .collect::<Result<Vec<_>>>()?;
        let batch = Fp32Batch::new(&plans)?;
        let before = self.compute.state.current_value;
        let tx = self.tx.state.current_value;
        let rx = self.rx.state.current_value;
        for (span, bytes) in buffers.into_iter().zip(request.buffers) {
            self.upload(span, bytes)?;
        }
        let mut pages = 0;
        for plan in batch.members() {
            for tile in 0..plan.tile_count() {
                let mut program = Vec::with_capacity(368);
                for engine in 0..2 {
                    let desc =
                        plan.descriptor(tile, engine ^ u32::from(request.swap_engines), 0)?;
                    program.extend(packets::mme_program(desc.words())?);
                }
                // Page zero is reusable only after the previous paired drain.
                let job = self.put_page(
                    0,
                    Group::Mme,
                    &program,
                    &packets::mme_context(CMD_COMMIT),
                    &packets::mme_ecb(736, true)?,
                )?;
                self.execute(&[job])?;
                pages += 1;
            }
        }
        let output = self.download(buffers[2])?;
        if verify_inputs {
            for (span, bytes) in buffers[..2].iter().zip(request.buffers) {
                if self.download(*span)? != bytes {
                    return Err("FP32 GEMM modified an input".into());
                }
            }
        }
        let copies = buffers.map(|s| s.bytes().div_ceil(STAGING));
        let uploads = copies.iter().sum::<u64>();
        let downloads = if verify_inputs { uploads } else { copies[2] };
        if self.compute.state.current_value - before != pages
            || self.tx.state.current_value - tx != uploads + pages
            || self.rx.state.current_value - rx != downloads + pages
        {
            return Err("FP32 completion count mismatch".into());
        }
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn batch_offsets_are_checked_before_dispatch() {
        let hbm = Arena::hbm(0x1001_6000_4000_0000, 32 << 20)
            .unwrap()
            .backing();
        let sram = Arena::sram(SRAM_BYTES).unwrap().backing();
        let shared = Arena::hbm(hbm.address() + (64 << 20), PAGE)
            .unwrap()
            .backing();
        let binding = Fp32Binding {
            dimensions: [4, 128, 257],
            b_layout: BLayout::Nk,
            offsets: [0; 3],
            row_strides: [128, 128, 257],
        };
        let second = Fp32Binding {
            offsets: [1024, 257 * 256, 4 * 257 * 4],
            ..binding
        };
        let request = Fp32Request {
            buffers: [&[0; 2048], &[0; 257 * 512], &[0; 8 * 257 * 4]],
            placement: [Memory::Hbm, Memory::Sram, Memory::Hbm],
            bindings: &[binding, second],
            swap_engines: false,
        };
        let buffers = request.place(hbm, sram, shared).unwrap();
        assert!(request.place(hbm, sram, hbm).is_err());
        assert!(
            request
                .place(hbm.subspan(0, 2048).unwrap(), sram, shared)
                .is_err()
        );
        assert!(Span::disjoint(&buffers));
        let first = binding.bind(buffers).unwrap();
        let last = second.bind(buffers).unwrap();
        assert!(Fp32Batch::new(&[first, last]).is_ok());
        for i in 0..3 {
            for step in [1, if i == 2 { 4 } else { 2 }] {
                let mut bad = second;
                bad.offsets[i] += step;
                assert!(bad.bind(buffers).is_err());
            }
            let mut bad = second;
            bad.offsets[i] = u64::MAX;
            assert!(bad.bind(buffers).is_err());
            bad = second;
            bad.row_strides[i] -= 1;
            assert!(bad.bind(buffers).is_err());
        }
        let mut overlap = second;
        overlap.offsets[2] -= 4;
        assert!(Fp32Batch::new(&[first, overlap.bind(buffers).unwrap()]).is_err());
    }
}
