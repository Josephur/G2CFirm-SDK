//! IEEE CRC-32 and Gaudi2 B7 SPI-DMA word-swapped CRC-32 codecs.
//!
//! Sources:
//! - Standard IEEE 802.3 CRC-32 (`0xEDB8_8320`): Linux `crc32_le` / COMMS descriptors (`hl_boot_if.h`)
//! - B7 SPI-DMA CRC-32 (Tier C `gaudi2-spi-boot-chain-1.24.1` B5/B7, `post-image-spi.sh`):
//!   each 32-bit little-endian word in a SPI chunk is byte-swapped prior to IEEE CRC-32 accumulation,
//!   and the resulting digest is stored as a 32-bit **big-endian** trailer.

use crate::ProtoError;

const CRC32_POLY_REFLECTED: u32 = 0xEDB8_8320;

/// Compute standard IEEE 802.3 CRC-32 (zlib / Ethernet / COMMS descriptor `crc32`).
pub const fn ieee_crc32(bytes: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    let mut i = 0;
    while i < bytes.len() {
        crc ^= bytes[i] as u32;
        let mut bit = 0;
        while bit < 8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (CRC32_POLY_REFLECTED & mask);
            bit += 1;
        }
        i += 1;
    }
    !crc
}

/// Feed one 32-bit little-endian word into an ongoing CRC-32 state.
#[inline]
const fn crc32_update_bytes(mut crc: u32, chunk: [u8; 4]) -> u32 {
    let mut j = 0;
    while j < 4 {
        crc ^= chunk[j] as u32;
        let mut bit = 0;
        while bit < 8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (CRC32_POLY_REFLECTED & mask);
            bit += 1;
        }
        j += 1;
    }
    crc
}

/// Compute Gaudi2 B7 SPI-DMA CRC-32: standard IEEE CRC-32 over 4-byte words byte-swapped.
///
/// If `bytes.len()` is not a multiple of 4, trailing bytes are padded with zeros on the right
/// (matching `dd conv=sync bs=4` in `post-image-spi.sh` before `swap_file`).
pub const fn spi_dma_crc32(bytes: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    let mut i = 0;
    while i + 4 <= bytes.len() {
        let word = u32::from_le_bytes([bytes[i], bytes[i + 1], bytes[i + 2], bytes[i + 3]]);
        crc = crc32_update_bytes(crc, word.swap_bytes().to_le_bytes());
        i += 4;
    }
    if i < bytes.len() {
        let mut tail = [0u8; 4];
        let mut k = 0;
        while i + k < bytes.len() {
            tail[k] = bytes[i + k];
            k += 1;
        }
        let word = u32::from_le_bytes(tail);
        crc = crc32_update_bytes(crc, word.swap_bytes().to_le_bytes());
    }
    !crc
}

/// Gaudi2 64 KiB preboot SPI block geometry (finding `gaudi2-spi-boot-chain-1.24.1` B5/B7).
pub const SPI_BLOCK_SIZE: usize = 0x1_0000; // 65,536 B
pub const SPI_BLOCK_DATA_MAX: usize = 0xFFF0; // 65,520 B
pub const SPI_BLOCK_TRAILER_PAD: usize = 12;

/// Encode one SPI flash chunk (`<= 0xFFF0` data bytes + 4B big-endian B7 CRC + 12B zero trailer).
pub fn encode_spi_chunk(data: &[u8], out: &mut [u8; SPI_BLOCK_SIZE]) -> Result<usize, ProtoError> {
    if data.is_empty() || data.len() > SPI_BLOCK_DATA_MAX || !data.len().is_multiple_of(4) {
        return Err(ProtoError::InvalidSize {
            expected: SPI_BLOCK_DATA_MAX,
            actual: data.len(),
        });
    }
    out.fill(0);
    out[..data.len()].copy_from_slice(data);
    let crc = spi_dma_crc32(data);
    out[data.len()..data.len() + 4].copy_from_slice(&crc.to_be_bytes());
    Ok(if data.len() == SPI_BLOCK_DATA_MAX {
        SPI_BLOCK_SIZE
    } else {
        // Tail chunk: aligned data + 4B BE CRC (+ optional remaining padding if <= 12B)
        data.len() + 4
    })
}

/// Verify one framed SPI chunk's B7 CRC-32 and extract the clean data slice length.
pub fn verify_spi_chunk(chunk_with_crc: &[u8]) -> Result<&[u8], ProtoError> {
    if chunk_with_crc.len() < 8 || !chunk_with_crc.len().is_multiple_of(4) {
        return Err(ProtoError::InvalidSize {
            expected: 8,
            actual: chunk_with_crc.len(),
        });
    }
    let data = if chunk_with_crc.len() == SPI_BLOCK_SIZE {
        &chunk_with_crc[..SPI_BLOCK_DATA_MAX]
    } else {
        &chunk_with_crc[..chunk_with_crc.len() - 4]
    };
    let trailer_off = data.len();
    let expected = u32::from_be_bytes([
        chunk_with_crc[trailer_off],
        chunk_with_crc[trailer_off + 1],
        chunk_with_crc[trailer_off + 2],
        chunk_with_crc[trailer_off + 3],
    ]);
    let actual = spi_dma_crc32(data);
    if expected != actual {
        return Err(ProtoError::CrcMismatch { expected, actual });
    }
    Ok(data)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ieee_crc32_known_vector() {
        assert_eq!(ieee_crc32(b"123456789"), 0xCBF4_3926);
        assert_eq!(ieee_crc32(b""), 0x0000_0000);
    }

    #[test]
    fn spi_dma_crc_word_swap_matches_manual_swap() {
        let data = [0x01, 0x02, 0x03, 0x04, 0xAA, 0xBB, 0xCC, 0xDD];
        let swapped = [0x04, 0x03, 0x02, 0x01, 0xDD, 0xCC, 0xBB, 0xAA];
        assert_eq!(spi_dma_crc32(&data), ieee_crc32(&swapped));
    }

    #[test]
    fn spi_chunk_roundtrip() {
        let mut block = [0u8; SPI_BLOCK_SIZE];
        let payload = [0x11u8; SPI_BLOCK_DATA_MAX];
        let len = encode_spi_chunk(&payload, &mut block).unwrap();
        assert_eq!(len, SPI_BLOCK_SIZE);
        let decoded = verify_spi_chunk(&block).unwrap();
        assert_eq!(decoded, &payload[..]);
        block[100] ^= 0xFF;
        assert!(matches!(verify_spi_chunk(&block), Err(ProtoError::CrcMismatch { .. })));
    }
}
