// SPDX-License-Identifier: MIT OR Apache-2.0
//! A separately pinned, non-copy example. See tpc/add.c and build-add.sh.
use super::{Element, KernelSpec, Operand, Tensor};
use crate::packets::PacketError;

/// Add a BF16 scalar to each row of two dense, 128-wide BF16 views.
/// SRF0 contains a finite BF16 value in the low 16 bits, with zero high bits.
///
/// Prepare a launch offline. The caller uploads and verifies the returned
/// image at `code` before submitting the program with its work context.
///
/// ```
/// use g2cf_exec::{arena::Span, kernel::Kernel, packets::PacketError,
///     tpc::{BF16_ADD, Cache, IndexSpace, Launch, Tensor}};
///
/// fn prepare(text: &[u8], owned: &[Span], code: Span, x: Span, y: Span)
///     -> Result<(Vec<u8>, Launch), PacketError>
/// {
///     let kernel = BF16_ADD.authenticate(Kernel::binary(text)?)?;
///     let tensors = [Tensor::dense(x, &[128, 376])?, Tensor::dense(y, &[128, 376])?];
///     let space = IndexSpace {
///         base: [0; 5], grid: [1, 376, 1, 1, 1],
///         box_size: [1, 16, 1, 1, 1], first_tpc: 0,
///     };
///     let work = kernel.launch(owned, code, &tensors, &[0x4000], space, Cache::Prefetch)?;
///     Ok((kernel.image(), work))
/// }
/// ```
pub const BF16_ADD: KernelSpec<'static> = KernelSpec {
    text_sha384: [
        0x8c, 0x90, 0x8c, 0x5e, 0x03, 0x6f, 0x5b, 0x59, 0xf8, 0xdf, 0x43, 0x12, 0xba, 0x8a, 0x1c,
        0x07, 0x78, 0xed, 0xa6, 0xa6, 0x8f, 0x5e, 0x93, 0xd2, 0xfb, 0x74, 0x73, 0x9d, 0x70, 0xc8,
        0x23, 0x4b, 0xc0, 0xd8, 0xd8, 0x50, 0xe2, 0xe7, 0x3a, 0xf2, 0xeb, 0xf1, 0x7f, 0xe9, 0xcd,
        0xd6, 0xc7, 0x1d,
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
        let rows = space.grid[1];
        if space.base != [0; 5] || space.grid != [1, rows, 1, 1, 1] || tensors.len() != 2 {
            return Err(PacketError::Job);
        }
        for t in tensors {
            if *t != Tensor::dense(t.buffer, &[128, rows])? {
                return Err(PacketError::Job);
            }
        }
        Ok(())
    },
};
