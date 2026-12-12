// SPDX-License-Identifier: MIT OR Apache-2.0
use crate::packets::PacketError;
use g2cf_proto::crypto::sha256;

pub const H6_BYTES: u64 = 819_200;
/// Version of the raw Gaudi 2 H6 byte stream accepted by this API.
pub const H6_VERSION: u32 = 1;
/// coefficientsTableH6, 1.24.2-481. No coefficient bytes are distributed.
pub const H6_SHA256: [u8; 32] = [
    0xd6, 0x34, 0x67, 0x03, 0x2b, 0x7b, 0xd4, 0x3b, 0x5c, 0x34, 0x4e, 0xea, 0xa7, 0x98, 0xda, 0x73,
    0xbd, 0x98, 0x43, 0xcd, 0xe6, 0x6a, 0x54, 0xd4, 0xc6, 0x0c, 0x3c, 0xae, 0x77, 0x77, 0xc7, 0xa5,
];

/// Caller-authorized immutable data. The host slice is copied through
/// staging, so alignment applies to the HBM allocation only.
pub struct Coefficients<'a>(&'a [u8]);

impl<'a> Coefficients<'a> {
    pub fn verify(version: u32, data: &'a [u8]) -> Result<Self, PacketError> {
        if data.len() as u64 != H6_BYTES {
            return Err(PacketError::Length);
        }
        if version != H6_VERSION || sha256(data) != H6_SHA256 {
            return Err(PacketError::Job);
        }
        Ok(Self(data))
    }

    pub fn bytes(&self) -> &[u8] {
        self.0
    }
}

#[test]
fn requires_the_pinned_format_and_digest() {
    let data = vec![0; H6_BYTES as usize + 1];
    for n in [0, data.len() - 2, data.len()] {
        assert!(matches!(
            Coefficients::verify(1, &data[..n]),
            Err(PacketError::Length)
        ));
    }
    for version in [0, 1, 2] {
        assert!(matches!(
            Coefficients::verify(version, &data[1..]),
            Err(PacketError::Job)
        ));
    }
}
