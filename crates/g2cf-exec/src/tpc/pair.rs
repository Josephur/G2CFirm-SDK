// SPDX-License-Identifier: MIT OR Apache-2.0
//! Checked no-lookup pairwise BF16 TPC kernel. See tpc/pair.c and build-pair.sh.
use super::{Element, KernelSpec, Operand, Tensor};
use crate::packets::PacketError;

/// Transform two contiguous row halves into one output row:
/// `output[row, chunk] = (input[row, 0, chunk] + bias) * input[row, 1, chunk]`,
/// with 128 BF16 elements per chunk. SRF0 holds a finite BF16 bias in its low
/// 16 bits, with zero high bits.
pub const BF16_PAIR: KernelSpec<'static> = KernelSpec {
    text_sha384: [
        0xd5, 0x1a, 0xee, 0x7c, 0x6a, 0x60, 0xaf, 0xa8, 0x5f, 0x2d, 0x3a, 0x8c, 0xdd, 0x1f, 0xdd,
        0xfd, 0x92, 0x81, 0xc6, 0x44, 0x5a, 0xd0, 0x7a, 0xf7, 0xf7, 0x73, 0x56, 0xb0, 0x80, 0x16,
        0x89, 0xcb, 0xbf, 0x5e, 0x57, 0xef, 0xcd, 0x92, 0xf2, 0xd7, 0x6b, 0xb6, 0x5c, 0x07, 0xef,
        0x64, 0xca, 0x43,
    ],
    operands: &[
        Operand::Input(Element::Bf16),
        Operand::Output(Element::Bf16),
    ],
    scalar_words: 1,
    validate: |tensors, scalars, space| {
        let [bias] = scalars else {
            return Err(PacketError::Length);
        };
        if *bias > 0xffff || bias & 0x7f80 == 0x7f80 {
            return Err(PacketError::Job);
        }
        let chunks = space.grid[1];
        let rows = space.grid[2];
        if space.base != [0; 5] || space.grid != [1, chunks, rows, 1, 1] || tensors.len() != 2 {
            return Err(PacketError::Job);
        }
        if tensors[0] != Tensor::dense(tensors[0].buffer, &[128, chunks, 2, rows])?
            || tensors[1] != Tensor::dense(tensors[1].buffer, &[128, chunks, rows])?
        {
            return Err(PacketError::Job);
        }
        Ok(())
    },
};
