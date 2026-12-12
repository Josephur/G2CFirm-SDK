// SPDX-License-Identifier: MIT OR Apache-2.0
//! Checked no-lookup Compact MME route-table publisher TPC kernel.
//! See `tpc/route.c` and `tpc/build-route.sh`.

use super::{Element, KernelSpec, Operand, Tensor};
use crate::packets::PacketError;

/// Publish 32-bit Compact MME route words (`expert_id | (m_rows << 16)`) from a
/// resident `[64, chunks]` u32 table into a `[64, chunks]` u32 destination.
///
/// For each active lane (`m_rows != 0`), writes
/// `(m_rows << 16) | (((expert_id + id_delta) & id_mask) & 0xffff)`.
/// Empty lanes (`m_rows == 0`) always write `0`.
///
/// Scalars: `[id_delta, id_mask]`, both restricted to `0..=0xffff`.
pub const U32_ROUTE: KernelSpec<'static> = KernelSpec {
    text_sha384: [
        0x6e, 0x98, 0x88, 0xc4, 0x98, 0x4e, 0xe7, 0x11, 0x19, 0xf9, 0xca, 0xf0, 0xd8, 0x87, 0xb2,
        0x8b, 0x3e, 0x0f, 0xd5, 0x12, 0x70, 0x48, 0x03, 0x24, 0x90, 0x61, 0x7f, 0xb1, 0xe5, 0x63,
        0x2b, 0xb3, 0x08, 0x44, 0x48, 0x38, 0x55, 0xa6, 0x5b, 0x49, 0xc0, 0xb7, 0xf2, 0x4d, 0xa4,
        0x95, 0xe0, 0x03,
    ],
    operands: &[Operand::Input(Element::U32), Operand::Output(Element::U32)],
    scalar_words: 2,
    validate: |tensors, scalars, space| {
        let [id_delta, id_mask] = scalars else {
            return Err(PacketError::Length);
        };
        if *id_delta > 0xffff || *id_mask > 0xffff {
            return Err(PacketError::Job);
        }
        let chunks = space.grid[1];
        if space.base != [0; 5] || space.grid != [1, chunks, 1, 1, 1] || tensors.len() != 2 {
            return Err(PacketError::Job);
        }
        for tensor in tensors {
            if *tensor != Tensor::dense(tensor.buffer, &[64, chunks])? {
                return Err(PacketError::Job);
            }
        }
        Ok(())
    },
};
