// SPDX-License-Identifier: MIT OR Apache-2.0
//! Stock Gaudi 2 TPC launches on the 24-engine compute group.
//! Use [`KernelSpec`] for separately pinned programs and argument contracts.
//!
//! The legacy BF16 copy API below retains its own kernel pin. Its index
//! space and tensor descriptors form a fixed contract. See `tpc/README.md`
//! for the source pin, field provenance and offline observations.
//!
//! Load [`kernel_image`] once. Use [`first_copy_program`] to warm up, wait
//! for completion and check the destination, then use [`copy_program`] with
//! the same resident kernel. Both use [`copy_context`] and
//! [`crate::packets::tpc_ecb`] in a broadcast TPC job with a firmware SO set.
//! The TPC ARC owns the TID ranges, completion address and execute command.

mod add;
mod h6;
mod hazard;
pub use h6::{Coefficients, H6_BYTES, H6_SHA256, H6_VERSION};
pub use hazard::StaleAddress;
pub(crate) use hazard::stale_addresses;
mod launch;
pub mod native;
mod pair;
mod route;
mod scan;
pub use add::BF16_ADD;
pub use g2cf_proto::tpc_indirect::{Refresh, Scalars};
pub(crate) use launch::LaunchSequence;
pub use launch::{
    Authenticated, Cache, Element, IndexSpace, KernelSpec, KernelWindow, Launch, Operand, Tensor,
    TypedBinding, TypedPlan, U32Slice, ValidateArgs, WindowPacking,
};
pub use pair::BF16_PAIR;
pub use route::U32_ROUTE;
pub(crate) use scan::check_squeeze_store;

use crate::{arena::Arena, packets::PacketError};
use g2cf_proto::crypto::sha384;

const WIDTH: u32 = 128;
const ROWS: u32 = 49_152;
const TPCS: u32 = 24;
/// Size of each of the two disjoint HBM tensors.
pub const COPY_BYTES: u64 = WIDTH as u64 * ROWS as u64 * 2;
/// Reserve a complete aligned instruction prefetch window in shared HBM.
pub const KERNEL_BYTES: u64 = 64 * 1024;

// Tier B: `TPCProgramHeader::partialStore` in `tpc_kernels/include/tpc_elf_api.hpp`
// (`#pragma pack(push, 1)`): little-endian `uint16_t` tensor bitmask at bytes 42..44
// inside the 262-byte `.tpc_metadata` binary section (`TPCMetadataSectionSize = 262`
// in `tpc_llvm` `TPCMetadataSection.cpp`, where earlier versions zero-fill bytes 30..262).
const TPC_METADATA_PARTIAL_STORE_OFFSET: usize = 42;
const TPC_METADATA_MIN_BYTES: usize = TPC_METADATA_PARTIAL_STORE_OFFSET + 2;

/// Read the `partialStore` tensor bitmask (`uint16_t` at bytes `42..44`) from
/// a binary `.tpc_metadata` section.
///
/// Fails closed with [`PacketError::Length`] if `metadata` is shorter than 44
/// bytes.
///
/// Tier B provenance: `TPCProgramHeader::partialStore` in
/// `tpc_kernels/include/tpc_elf_api.hpp`. `tpc-llvm` sets bits in this mask
/// for ordinary bounded partial tensor stores (`v_*_st_tnsr_partial` ->
/// `ST_TNSR` Store-slot opcode `0b001011` with `SW_PARTIAL`), and Gaudi 2
/// `TENSOR_CONFIG` (`specs/gaudi2/asic_reg_structs/tpc_tensor_regs.h`) has no
/// `partialStore` bit; a non-zero mask is therefore informational and not by
/// itself an error.
pub fn tpc_metadata_partial_store(metadata: &[u8]) -> Result<u16, PacketError> {
    let bytes: [u8; 2] = metadata
        .get(TPC_METADATA_PARTIAL_STORE_OFFSET..TPC_METADATA_MIN_BYTES)
        .ok_or(PacketError::Length)?
        .try_into()
        .map_err(|_| PacketError::Length)?;
    Ok(u16::from_le_bytes(bytes))
}

/// Structurally validate a binary `.tpc_metadata` section before loading a
/// TPC ELF.
///
/// Fails closed with [`PacketError::Length`] if the section is truncated below
/// the `partialStore` field (44 bytes).
///
/// A non-zero `partialStore` bitmask is permitted: `tpc-llvm` sets it for
/// ordinary bounded partial tensor stores (`v_*_st_tnsr_partial` -> `ST_TNSR`
/// Store-slot opcode `0b001011` with `SW_PARTIAL`), which execute natively on
/// Gaudi 2 without special `TENSOR_CONFIG` setup (Tier B:
/// `specs/gaudi2/asic_reg_structs/tpc_tensor_regs.h` has no `partialStore`
/// bit). Unsupported `ST_TNSR_SQZ` (Store-slot opcode `0b010110` = `0x16`,
/// Tier B: `tpc-llvm` `TPCInstrInfo.td`) is rejected fail-closed with
/// [`PacketError::SqueezeStore`] during `.text` instruction scanning in
/// [`crate::kernel::Kernel::binary`] and [`crate::kernel::Kernel::elf`].
/// Callers that wish to inspect the bitmask can call
/// [`tpc_metadata_partial_store`].
pub fn check_tpc_metadata(metadata: &[u8]) -> Result<(), PacketError> {
    let _ = tpc_metadata_partial_store(metadata)?;
    Ok(())
}

const TEXT_BYTES: usize = 1120;
const TEXT_SHA384: [u8; 48] = [
    0x29, 0x7a, 0xfe, 0xfc, 0x3b, 0xe9, 0x41, 0x83, 0xe3, 0x33, 0x94, 0x56, 0x6f, 0xe2, 0x03, 0xed,
    0xc8, 0xd1, 0x59, 0xfb, 0xf0, 0xbe, 0x03, 0x37, 0xac, 0x0c, 0x1d, 0x7c, 0xf7, 0x89, 0x92, 0xe7,
    0x14, 0x89, 0xff, 0xe5, 0x93, 0xd5, 0x0a, 0xd7, 0x9a, 0xf5, 0xf4, 0x37, 0x41, 0x8f, 0x74, 0x72,
];

/// Check the extracted kernel text before any DMA. Zero the entire prefetch
/// window. The input is raw `.text` produced by `tpc/build-copy.sh`.
pub fn kernel_image(text: &[u8]) -> Result<Vec<u8>, PacketError> {
    if text.len() != TEXT_BYTES {
        return Err(PacketError::Length);
    }
    if sha384(text) != TEXT_SHA384 {
        return Err(PacketError::Job);
    }
    let mut image = vec![0; KERNEL_BYTES as usize];
    image[..TEXT_BYTES].copy_from_slice(text);
    Ok(image)
}

/// Broadcast `tpc_wd_ctxt_t` in dwords. Each engine receives one 2,048-row
/// box at a different offset. The first virtual signal increment is 32.
pub const fn copy_context() -> [u32; 22] {
    let mut wd = [0; 22];
    // index_space_tensor_t: base[5] = 0, then grid_size[5], box_size[5].
    let mut dim = 0;
    while dim < 5 {
        wd[5 + dim] = 1;
        wd[10 + dim] = 1;
        dim += 1;
    }
    wd[6] = ROWS;
    wd[11] = ROWS / TPCS;
    wd[15] = 1 << 8; // switch_bit, shuffle_index=0, virtual_sob_bitmap=0
    wd[16] = 32 << 16; // sig_inc_value, tensor_id and tensor_id2 unused
    wd
}

/// First launch only. Includes the one-time instruction prefetch and the
/// matching self-signaled CP4 fence 2 before the execution descriptor.
pub fn first_copy_program(src: u64, dst: u64, kernel: u64) -> Result<Vec<u32>, PacketError> {
    program(src, dst, kernel, true)
}

/// Steady-state QMAN payload. No engine barrier or CP fence. Keep the code
/// resident and immutable at the same address used for [`first_copy_program`].
/// The caller owns all three allocations and must check their capacities.
pub fn copy_program(src: u64, dst: u64, kernel: u64) -> Result<Vec<u32>, PacketError> {
    program(src, dst, kernel, false)
}

const MB: u32 = 1 << 31;
const SWITCH: u32 = 1 << 30;
const EB: u32 = 1 << 29;
const WREG32: u32 = 1 << 24;
const BULK: u32 = 2 << 24;
const WR64_SHORT: u32 = 0x12 << 24;

fn write(out: &mut Vec<u32>, reg: u32, word: u32, flags: u32) {
    out.extend([word, flags | WREG32 | (reg << 8)]);
}

// All target registers are dword-aligned. WREG_64_SHORT uses address bits
// 15:2 in control bits 23:10. The base index occupies bits 8:5.
fn pointer(out: &mut Vec<u32>, reg: u32, slot: u32) {
    out.extend([0, MB | WR64_SHORT | (reg << 8) | (slot << 5)]);
}

fn tensor(out: &mut Vec<u32>, base: u32, t: &Tensor, element: Element) {
    // CFG_QM_TENSOR_n. The low/high base words are already populated.
    // Tier B (`specs/gaudi2/asic_reg_structs/tpc_tensor_regs.h`): Gaudi 2
    // TENSOR_CONFIG has no `partialStore` bit (`data_type`, `valid_dim_mask`,
    // `last_dim64`, `last_dim`, `rmw_set`, `rmw_op`, `dup_oob`, `l0cd`,
    // `t_pref_dis`). Bounded `ST_TNSR` + `SW_PARTIAL` runs with standard
    // TENSOR_CONFIG; unsupported `ST_TNSR_SQZ` (store opcode 0x16) is rejected
    // by `.text` instruction scanning in `Kernel::binary` / `Kernel::elf`.
    write(out, base + 8, 0, MB); // padding value
    let last = t.size.iter().rposition(|&size| size > 1).unwrap_or(0) as u32;
    let config = element as u32 | (0x1f << 8) | (last << 16);
    out.extend([8, MB | BULK | ((base + 12) << 8), config]);
    for dim in 0..5 {
        out.extend([t.size[dim], t.stride[dim]]);
    }
    out.push(0); // PREF_STRIDE
    // Preserve the observed 32-bit compatibility values for all five
    // DIM_n_SIZE_STRIDE_HIGH registers. The last is outside the bulk write.
    out.extend([1 << 16; 4]);
    write(out, base + 0x4c, 1 << 16, MB);
}

fn program(src: u64, dst: u64, kernel: u64, first: bool) -> Result<Vec<u32>, PacketError> {
    let hbm = |addr, len| {
        Arena::hbm(addr, len)
            .map(|a| a.backing())
            .map_err(|_| PacketError::Address)
    };
    let src = hbm(src, COPY_BYTES)?;
    let dst = hbm(dst, COPY_BYTES)?;
    let code = hbm(kernel, KERNEL_BYTES)?;
    if !(src.address() | dst.address()).is_multiple_of(128) || !kernel.is_multiple_of(KERNEL_BYTES)
    {
        return Err(PacketError::Alignment);
    }
    if src.overlaps(dst) || src.overlaps(code) || dst.overlaps(code) {
        return Err(PacketError::Address);
    }
    // Preserve the audited all-HBM address table and WR64 relocations.
    let mut out = Vec::with_capacity(if first { 104 } else { 68 });
    if first {
        prefetch(&mut out, kernel, Fetch::Full);
    }
    out.extend([3, MB | BULK | (0xa900 << 8)]);
    for base in [kernel, src.address(), dst.address()] {
        out.extend([base as u32, (base >> 32) as u32]);
    }
    if first {
        wait_prefetch(&mut out);
    }
    pointer(&mut out, 0xb5dc, 1);
    pointer(&mut out, 0xb62c, 2);
    pointer(&mut out, 0xbae4, 0);
    for (reg, span) in [(0xb5dc, src), (0xb62c, dst)] {
        tensor(
            &mut out,
            reg,
            &Tensor::dense(span, &[WIDTH, ROWS])?,
            Element::Bf16,
        );
    }
    Ok(finish(out, &[], false))
}

// Tier B, reg_tpc_cmd in asic_reg_structs/tpc_regs.h. The prefetch
// address and the CP fence are identical for both transfer sizes.
#[derive(Clone, Copy)]
enum Fetch {
    Half,
    Full,
}

impl Fetch {
    const fn command(self) -> u32 {
        match self {
            Self::Half => 1 << 5,
            Self::Full => 1 << 4,
        }
    }
}

fn prefetch(out: &mut Vec<u32>, kernel: u64, fetch: Fetch) {
    // Preserve the observed 128-byte topology setup, including the
    // repeated zero writes to TSB_CFG_MTRR_2_0 and final engine barrier.
    for _ in 0..13 {
        write(out, 0xbc38, 0, 0);
    }
    write(out, 0xbda0, kernel as u32, 0);
    write(out, 0xbda4, (kernel >> 32) as u32, 0);
    write(out, 0xbd94, fetch.command(), EB);
}

fn wait_prefetch(out: &mut Vec<u32>) {
    write(out, 0xa2c8, 1, MB); // CP_FENCE2_RDATA_4
    out.extend([(2 << 30) | (1 << 16) | 1, 8 << 24]);
}

// Do not use successive WR64 base-table patches across address spaces.
// Write the complete CFG_QM pointer with the upper half first. See
// docs/DIRECT_SCAL_CHAIN.md for the observed mixed-address failure.
fn absolute(out: &mut Vec<u32>, reg: u32, base: u64) {
    write(out, reg + 4, (base >> 32) as u32, MB);
    write(out, reg, base as u32, MB);
}

fn tensor_base(i: usize) -> u32 {
    0xb5dc + i as u32 * 0x50
}

fn scalar(out: &mut Vec<u32>, i: usize, value: u32) {
    write(out, 0xbb20 + 4 * i as u32, value, MB);
}

fn return_to_arc(out: &mut Vec<u32>) {
    write(out, 0xbba0, 0, MB | SWITCH); // KERNEL_ID_INC
}

fn encode(
    kernel: u64,
    entry: u32,
    tensors: &[Tensor],
    operands: &[Operand],
    scalars: &[u32],
    fetch: Option<Fetch>,
    small_vlm: bool,
) -> (Vec<u32>, usize) {
    let (out, prefetch_words, _) =
        encode_with_bases(kernel, entry, tensors, operands, scalars, fetch, small_vlm, None)
            .expect("static TPC encode is infallible");
    (out, prefetch_words)
}

#[allow(clippy::too_many_arguments)]
fn encode_with_bases(
    kernel: u64,
    entry: u32,
    tensors: &[Tensor],
    operands: &[Operand],
    scalars: &[u32],
    fetch: Option<Fetch>,
    small_vlm: bool,
    bases: Option<&crate::packets::dag::DynamicBaseLayout>,
) -> Result<(Vec<u32>, usize, bool), PacketError> {
    let mut out = Vec::with_capacity(50 + 26 * tensors.len() + 2 * scalars.len());
    if let Some(width) = fetch {
        prefetch(&mut out, kernel, width);
        wait_prefetch(&mut out);
    }
    let prefetch_words = out.len();
    absolute(&mut out, 0xbae4, kernel + u64::from(entry));
    let mut used_dynamic = false;
    for (i, (t, operand)) in tensors.iter().zip(operands).enumerate() {
        let reg = tensor_base(i);
        if let Some(layout) = bases {
            if let Some(dyn_ref) = layout.resolve_span(t.buffer)? {
                let pkt = g2cf_proto::qman::encode_wreg64_auto(
                    reg as u16,
                    dyn_ref.slot,
                    dyn_ref.offset,
                    false,
                    false,
                    true,
                )
                .map_err(|_| PacketError::Address)?;
                out.extend_from_slice(pkt.as_slice());
                used_dynamic = true;
            } else {
                absolute(&mut out, reg, t.buffer.address());
            }
        } else {
            absolute(&mut out, reg, t.buffer.address());
        }
        tensor(&mut out, reg, t, operand.element());
    }
    Ok((finish(out, scalars, small_vlm), prefetch_words, used_dynamic))
}

fn finish(mut out: Vec<u32>, scalars: &[u32], small_vlm: bool) -> Vec<u32> {
    write(&mut out, 0xbadc, (1 << 31) | 1, MB); // SYNC_OBJECT_MESSAGE += 1
    // SMALL_VLM, ASO_EVICT_L0, NUM_VALID_SRFS, read/write tokens, IRF_32BIT_COMPATIBILITY.
    // Tier B: specs/gaudi2/asic_reg_structs/tpc_non_tensor_descriptor_regs.h +
    // synapse/src/platform/gaudi2/graph_compiler/tpc_descriptor_generator.cpp.
    // Special-function kernels partition 80 KiB VLM SRAM into 16 KiB VLM + 64 KiB LUT cache.
    let config = u32::from(small_vlm)
        | (1 << 1)
        | ((scalars.len() as u32) << 2)
        | (32 << 8)
        | (6 << 16)
        | (1 << 24);
    write(&mut out, 0xbb14, config, MB);
    write(&mut out, 0xbb18, 0, MB); // KERNEL_ID
    for i in 0..scalars.len().max(1) {
        // The zero-argument copy's audited program explicitly clears SRF_0.
        scalar(&mut out, i, scalars.get(i).copied().unwrap_or(0));
    }
    return_to_arc(&mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    const SRC: u64 = 0x1001_6000_1000_0000;
    const DST: u64 = SRC + COPY_BYTES;
    const KERNEL: u64 = 0x1001_6000_5100_0000;

    fn digest(words: &[u32]) -> [u8; 48] {
        sha384(
            &words
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )
    }

    #[test]
    fn matches_relocated_offline_copy() {
        // Independent SHA-384s of the observed QMAN bodies concatenated in
        // ECB order after relocating the five patch points. See tpc/README.md.
        let first = first_copy_program(SRC, DST, KERNEL).unwrap();
        let steady = copy_program(SRC, DST, KERNEL).unwrap();
        assert_eq!((first.len() * 4, steady.len() * 4), (416, 272));
        assert_eq!(
            digest(&first),
            [
                0xb8, 0x38, 0x97, 0x3d, 0x07, 0x28, 0x3e, 0xdf, 0xbe, 0x44, 0x61, 0xcf, 0x17, 0x24,
                0x79, 0x7c, 0xb2, 0xdc, 0x98, 0x21, 0x8d, 0x41, 0xa5, 0xac, 0x41, 0x11, 0x5d, 0x71,
                0x9e, 0x20, 0xaa, 0x9e, 0xed, 0x4d, 0xa2, 0x78, 0x2f, 0xac, 0xb4, 0x63, 0x14, 0xaf,
                0xca, 0x11, 0x17, 0xd2, 0x3c, 0xfc
            ]
        );
        assert_eq!(
            digest(&steady),
            [
                0x29, 0xa3, 0x3b, 0x50, 0x03, 0xd3, 0x30, 0xac, 0x97, 0xda, 0xd6, 0xd8, 0xb1, 0x28,
                0xc7, 0x99, 0xd4, 0x31, 0xcb, 0x66, 0x70, 0x1d, 0xc7, 0x80, 0x10, 0xbf, 0xa6, 0xc2,
                0x1f, 0x2a, 0xe0, 0x08, 0x97, 0x85, 0x89, 0xbf, 0x30, 0x46, 0xde, 0x01, 0x06, 0x07,
                0xb4, 0xe1, 0xbe, 0xc5, 0x65, 0x8d
            ]
        );
        assert_eq!(
            digest(&copy_context()),
            [
                0xf9, 0xfc, 0x89, 0x20, 0x54, 0x89, 0x1c, 0xd5, 0x0b, 0x64, 0x74, 0x4a, 0x7f, 0x34,
                0xdd, 0x3c, 0x88, 0x88, 0x0e, 0x1b, 0x58, 0x7c, 0x94, 0xd0, 0x03, 0xa8, 0x31, 0xfc,
                0x9e, 0x36, 0x05, 0x5c, 0x99, 0x55, 0xa8, 0xa3, 0x95, 0x9a, 0x44, 0x78, 0xda, 0x27,
                0xed, 0x6f, 0x75, 0x90, 0xe7, 0xc8
            ]
        );
    }

    #[test]
    fn broadcast_covers_one_box_per_tpc() {
        let wd = copy_context();
        assert_eq!(wd[..5], [0; 5]);
        assert_eq!(wd[5..10], [1, ROWS, 1, 1, 1]);
        assert_eq!(wd[10..15], [1, 2048, 1, 1, 1]);
        assert_eq!(wd[11] * TPCS, wd[6]);
        assert_eq!(COPY_BYTES, 12 << 20);
        let ecb = crate::packets::tpc_ecb(272).unwrap();
        assert_eq!(ecb.len(), 128);
        // LIST_SIZE, switch to static, 88-byte SCHED_DMA, WD with one
        // completion and no patches or virtual waits, then padding.
        assert_eq!(ecb[..6], [0x10020, 0x101, 0x5853, 0, 0x32, 0x7401]);
        let control = ecb[65];
        assert_eq!(control & 31, 5 | (1 << 4));
        assert_eq!((control >> 8) & 0xff, 0xfe);
        assert_eq!((control >> 16) & 0x1fff, 272);
        assert_eq!(control >> 29, 1);
        assert_eq!(ecb[66..68], [0, 0x101]);
    }

    #[test]
    fn rejects_bad_code_addresses_and_overlap() {
        assert_eq!(kernel_image(&[0; TEXT_BYTES - 1]), Err(PacketError::Length));
        assert_eq!(kernel_image(&[0; TEXT_BYTES]), Err(PacketError::Job));
        for build in [first_copy_program, copy_program] {
            for (src, dst, k) in [
                (0, DST, KERNEL),
                (SRC, u64::MAX - 127, KERNEL),
                (SRC, DST, 0x1000_ffff_fd00_0000),
                (0x1001_60ff_ffff_ff80, DST, KERNEL),
                (SRC + 1, DST, KERNEL),
                (SRC, DST + 2, KERNEL),
                (SRC, DST, KERNEL + 128),
                (SRC, DST - 128, KERNEL),
                (SRC, DST, SRC + COPY_BYTES - KERNEL_BYTES),
                (SRC, DST, DST),
                (KERNEL + 128, DST, KERNEL),
            ] {
                assert!(build(src, dst, k).is_err());
            }
            assert!(build(DST, SRC, SRC - KERNEL_BYTES).is_ok());
        }
    }

    #[test]
    fn tpc_metadata_partial_store_accessor_and_length_guard() {
        let mut meta = [0u8; 262];
        meta[..4].copy_from_slice(&20u32.to_le_bytes()); // version 20
        assert_eq!(tpc_metadata_partial_store(&meta), Ok(0));
        assert_eq!(check_tpc_metadata(&meta), Ok(()));
        assert_eq!(tpc_metadata_partial_store(&[]), Err(PacketError::Length));
        assert_eq!(
            tpc_metadata_partial_store(&meta[..43]),
            Err(PacketError::Length)
        );
        assert_eq!(check_tpc_metadata(&meta[..43]), Err(PacketError::Length));

        // Non-zero partialStore bitmasks (set by tpc-llvm for bounded
        // v_*_st_tnsr_partial) are readable and structurally accepted.
        for mask in [0x0002u16, 0x0004, 0x000e, 0x0020, 0xffff] {
            meta[42..44].copy_from_slice(&mask.to_le_bytes());
            assert_eq!(tpc_metadata_partial_store(&meta), Ok(mask));
            assert_eq!(check_tpc_metadata(&meta), Ok(()));
        }

        let msg = PacketError::SqueezeStore.to_string();
        assert!(msg.contains("ST_TNSR_SQZ"));
        assert!(msg.contains("0x16"));
        assert!(msg.contains("ST_TNSR_SQZ_FLUSH"));
    }
}

#[cfg(test)]
#[path = "tpc/tests.rs"]
mod launch_tests;
