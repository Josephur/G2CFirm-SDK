// SPDX-License-Identifier: MIT OR Apache-2.0
//! FP8-143 inputs with independent per-operand hardware exponent biases.
use super::*;
use crate::packets::dag::Operation;
use g2cf_mme_desc::{Descriptor, Fp8Matrix};

/// COut0 store precision, after full-K accumulation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Fp8Output {
    Bf16,
    Fp32,
}

/// A full-K FP8-143 product. All triples are in A, B, C order.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Fp8Binding {
    /// Logical M, K, N.
    pub dimensions: [u32; 3],
    pub b_layout: BLayout,
    /// Byte offsets from the start of each corresponding buffer.
    pub offsets: [u64; 3],
    /// Physical pitches in elements, with unit column stride.
    pub row_strides: [u32; 3],
    /// A and B exponent biases. Each must be one of 3, 7, 11, 15.
    pub biases: [u8; 2],
    pub output: Fp8Output,
}

impl Fp8Binding {
    /// Check the three live subviews and bind the corresponding resident DAG
    /// operation. Ownership is checked again by the submitting session.
    pub fn bind(&self, buffers: [Span; 3]) -> Result<Operation> {
        let [a, b, c] = views(buffers, self.offsets)?;
        let [m, k, n] = self.dimensions;
        let [lda, ldb, ldc] = self.row_strides;
        let [ba, bb] = self.biases;
        let a = Fp8Matrix::new(a.address(), a.bytes(), lda, ba);
        let b = Fp8Matrix::new(b.address(), b.bytes(), ldb, bb);
        Ok(match self.output {
            Fp8Output::Bf16 => Operation::Gemm(Gemm::fp8_143(
                m,
                k,
                n,
                self.b_layout,
                a,
                b,
                Bf16Matrix::new(c.address(), c.bytes(), ldc),
            )?),
            Fp8Output::Fp32 => Operation::Fp32(Fp32Gemm::fp8_143(
                m,
                k,
                n,
                self.b_layout,
                a,
                b,
                Fp32Matrix::new(c.address(), c.bytes(), ldc),
            )?),
        })
    }
}

/// Input bytes for a standalone, stock Stage 5 product. The entire initial C
/// allocation is uploaded and returned, including padding and guard regions.
pub struct Fp8Request<'a> {
    pub buffers: [&'a [u8]; 3],
    pub placement: [Memory; 3],
    pub binding: Fp8Binding,
    pub swap_engines: bool,
}

impl Fp8Request<'_> {
    fn pages(
        &self,
        buffers: [Span; 3],
    ) -> Result<impl Iterator<Item = Result<[Descriptor; 2]>> + use<>> {
        let op = self.binding.bind(buffers)?;
        let tiles = match &op {
            Operation::Gemm(g) => g.tile_count(),
            Operation::Fp32(g) => g.tile_count(),
            _ => return Err("expected one checked FP8 product".into()),
        };
        let swap = self.swap_engines;
        Ok((0..tiles).map(move |tile| {
            pair(swap, |engine| match &op {
                Operation::Gemm(g) => g.descriptor(tile, engine, 0),
                Operation::Fp32(g) => g.descriptor(tile, engine, 0),
                _ => unreachable!("validated above"),
            })
        }))
    }
}

/// Acquire an exclusive stock session for one request. Only paired MME work
/// descriptors are submitted. The MME applies both biases at register 0xb298.
pub fn fp8_gemm(request: &Fp8Request<'_>) -> Result<Vec<u8>> {
    with_session(|s| s.run_fp8(request, false))
}

impl Session {
    fn run_fp8(&mut self, request: &Fp8Request<'_>, check_inputs: bool) -> Result<Vec<u8>> {
        let buffers = place(
            request.buffers,
            request.placement,
            self.hbm,
            self.sram,
            self.shared_span()?,
        )?;
        self.run_matrix_pages(
            buffers,
            request.buffers,
            check_inputs,
            request.pages(buffers)?,
        )
    }
}

mod fixture;
pub use fixture::{fp8_preflight, fp8_sweep};
