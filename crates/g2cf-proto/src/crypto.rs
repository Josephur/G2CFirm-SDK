//! Zero-dependency `#![no_std]` SHA-256, SHA-384, Gaudi2 `rom_key_hashes`, `props784`, and
//! RSA-3072 PKCS#1 v1.5 `HFIT` offline cryptographic verifier.
//!
//! Sources:
//! - FIPS 180-4 (SHA-256, SHA-384) & RFC 8017 §8.2.2 (RSASSA-PKCS1-v1_5)
//! - `embedded/arcboot/gaudi2_arc_gnu/secureboot.c` (`rom_key_hashes[5]`, Tier B)
//! - `embedded/arcboot/gaudi2_arc_gnu/dev_security.h` (`PUB_KEY_SZ = 784`, Tier B)
//! - `embedded/buildroot-external/board/habanalabs/common/add-image-descriptor.sh` (Tier B)
//! - Shipped FW `1.24.1-482` `ppboot`, `preboot`, `boot-uboot`, `gaudi2-*.itb` (Tier C)
//!
//! Strictly verification-only: no private keys or signing secrets exist in this crate.

use crate::ProtoError;
use crate::boot_desc::{
    FIT_PUB_KEY_SIZE, FIT_SEC_DESC_SIZE, FIT_SEC_DESC_VER_MAJOR, FIT_SEC_DESC_VER_MINOR,
    FIT_SIGNATURE_SIZE, HlFitSecDesc,
};
use crate::fdt::FdtView;

pub const SHA384_DIGEST_SIZE: usize = 48;
pub const RSA3072_MODULUS_SIZE: usize = 384;
pub const PROPS784_SIZE: usize = 784;
pub const NUM_ROM_KEYS: usize = 5;

/// Gaudi2 mask-ROM trusted key SHA-384 hashes (`rom_key_hashes[5]` in
/// `embedded/arcboot/gaudi2_arc_gnu/secureboot.c`, Tier B).
///
/// Each hash is `SHA-384(props784)` where `props784` is:
/// `rsa,r-squared[384 BE] || rsa,modulus[384 BE] || rsa,exponent[8 BE] || n0-inverse[4 LE] || num-bits[4 LE]`.
pub const ROM_KEY_HASHES: [[u8; SHA384_DIGEST_SIZE]; NUM_ROM_KEYS] = [
    // Slot 0: Habana Public Key
    [
        0x08, 0x51, 0xe7, 0x07, 0xc1, 0x0a, 0xc8, 0x45, 0x51, 0x61, 0xb4, 0xdf, 0xb6, 0xd6, 0x89,
        0xbc, 0x57, 0xbb, 0xf9, 0xe2, 0x50, 0x4f, 0x44, 0x1f, 0x12, 0x4a, 0x73, 0x3d, 0xbb, 0xda,
        0x63, 0xf2, 0x76, 0x53, 0x6c, 0x12, 0xa1, 0x13, 0x37, 0x30, 0x03, 0xee, 0x79, 0xce, 0x20,
        0xa3, 0x32, 0x33,
    ],
    // Slot 1: Production Key 1 (active on shipped Gaudi2 1.24.1 / 1.24.2 firmware)
    [
        0x47, 0x9b, 0x51, 0x5d, 0xf9, 0x8b, 0xfd, 0x3d, 0x38, 0x3f, 0x19, 0x51, 0x40, 0x62, 0xcb,
        0x15, 0x2d, 0xae, 0x11, 0xe8, 0x1a, 0x91, 0x3e, 0x02, 0xa0, 0x80, 0x08, 0x9a, 0x62, 0x93,
        0xb7, 0x65, 0x73, 0xe1, 0x6f, 0x86, 0x32, 0x16, 0xea, 0x37, 0x48, 0x19, 0xb8, 0xe0, 0xc3,
        0x3b, 0x5a, 0xcf,
    ],
    // Slot 2: Production Key 2
    [
        0x48, 0x3c, 0x50, 0xfc, 0xf1, 0x3a, 0x56, 0x7a, 0x7b, 0x7c, 0xcc, 0x77, 0x66, 0xb3, 0x85,
        0x1b, 0x6f, 0x43, 0x60, 0xce, 0x16, 0x9a, 0xc4, 0x14, 0xd5, 0xcb, 0x11, 0x09, 0x66, 0xc0,
        0xfe, 0x42, 0xfe, 0x78, 0x79, 0x57, 0xdb, 0x06, 0x5c, 0x37, 0x2f, 0xe2, 0x81, 0xb0, 0x00,
        0x11, 0x9f, 0x8e,
    ],
    // Slot 3: Production Key 3
    [
        0x5c, 0xc8, 0xd6, 0xf3, 0x42, 0xdc, 0xa3, 0xdf, 0xb0, 0xa3, 0xa8, 0x73, 0x68, 0x54, 0x78,
        0x5e, 0x8c, 0xaf, 0x09, 0x0b, 0x0d, 0x41, 0xa8, 0xa1, 0xd9, 0xf8, 0x31, 0xdc, 0x95, 0x0f,
        0x84, 0x02, 0xb3, 0x2a, 0x61, 0xe4, 0x10, 0xd8, 0x39, 0xdf, 0x80, 0x27, 0xc1, 0x2e, 0xd5,
        0xd2, 0xb2, 0xcd,
    ],
    // Slot 4: Production Key 4
    [
        0xdb, 0x8c, 0x8c, 0xe7, 0x08, 0x19, 0x6b, 0x04, 0x76, 0x43, 0xa7, 0xe4, 0x34, 0x2d, 0x2e,
        0x8f, 0xf5, 0xdd, 0x20, 0xc9, 0xc7, 0x48, 0x0c, 0x4d, 0x80, 0x35, 0x18, 0x10, 0x8b, 0xb2,
        0x04, 0xd2, 0x79, 0xc1, 0x6b, 0x33, 0x07, 0x99, 0x21, 0x3a, 0xbf, 0x77, 0xfa, 0x6b, 0x53,
        0xf4, 0x27, 0x25,
    ],
];

/// Human-readable ROM key slot labels from `secureboot.c`.
pub const ROM_KEY_LABELS: [&str; NUM_ROM_KEYS] = [
    "Habana Public Key (slot 0)",
    "Production Key 1 (slot 1)",
    "Production Key 2 (slot 2)",
    "Production Key 3 (slot 3)",
    "Production Key 4 (slot 4)",
];

/// One-shot SHA-256 for pinned input images (FIPS 180-4 §§4.2.2, 5, 6.2).
pub fn sha256(data: &[u8]) -> [u8; 32] {
    let mut state = [
        0x6a09e667u32,
        0xbb67ae85,
        0x3c6ef372,
        0xa54ff53a,
        0x510e527f,
        0x9b05688c,
        0x1f83d9ab,
        0x5be0cd19,
    ];
    let (blocks, tail) = data.split_at(data.len() / 64 * 64);
    let mut pad = [0u8; 128];
    let len = if tail.len() < 56 { 64 } else { 128 };
    pad[..tail.len()].copy_from_slice(tail);
    pad[tail.len()] = 0x80;
    pad[len - 8..len].copy_from_slice(&((data.len() as u64) << 3).to_be_bytes());

    for block in blocks.chunks(64).chain(pad[..len].chunks(64)) {
        let mut w = [0u32; 64];
        for (slot, bytes) in w.iter_mut().zip(block.chunks(4)) {
            *slot = u32::from_be_bytes(bytes.try_into().unwrap());
        }
        for i in 16..64 {
            let x = w[i - 15];
            let y = w[i - 2];
            let s0 = x.rotate_right(7) ^ x.rotate_right(18) ^ (x >> 3);
            let s1 = y.rotate_right(17) ^ y.rotate_right(19) ^ (y >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = state;
        // Both sets of round constants use the same cube-root fractions.
        for (word, k) in w.into_iter().zip(SHA512_K) {
            let sum1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let sum0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let t1 = h
                .wrapping_add(sum1)
                .wrapping_add((e & f) ^ (!e & g))
                .wrapping_add((k >> 32) as u32)
                .wrapping_add(word);
            let t2 = sum0.wrapping_add((a & b) ^ (a & c) ^ (b & c));
            [a, b, c, d, e, f, g, h] = [t1.wrapping_add(t2), a, b, c, d.wrapping_add(t1), e, f, g];
        }
        for (slot, x) in state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
            *slot = slot.wrapping_add(x);
        }
    }
    let mut out = [0; 32];
    for (bytes, word) in out.chunks_mut(4).zip(state) {
        bytes.copy_from_slice(&word.to_be_bytes());
    }
    out
}

#[test]
fn sha256_known_answers() {
    for (message, expected) in [
        (
            &b"abc"[..],
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
        ),
        (
            b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
        ),
    ] {
        for (byte, hex) in sha256(message)
            .into_iter()
            .zip(expected.as_bytes().chunks(2))
        {
            assert_eq!(
                byte,
                u8::from_str_radix(core::str::from_utf8(hex).unwrap(), 16).unwrap()
            );
        }
    }
}

// === FIPS 180-4 SHA-384 ===

const SHA384_IV: [u64; 8] = [
    0xcbbb9d5dc1059ed8,
    0x629a292a367cd507,
    0x9159015a3070dd17,
    0x152fecd8f70e5939,
    0x67332667ffc00b31,
    0x8eb44a8768581511,
    0xdb0c2e0d64f98fa7,
    0x47b5481dbefa4fa4,
];

const SHA512_K: [u64; 80] = [
    0x428a2f98d728ae22, 0x7137449123ef65cd, 0xb5c0fbcfec4d3b2f, 0xe9b5dba58189dbbc,
    0x3956c25bf348b538, 0x59f111f1b605d019, 0x923f82a4af194f9b, 0xab1c5ed5da6d8118,
    0xd807aa98a3030242, 0x12835b0145706fbe, 0x243185be4ee4b28c, 0x550c7dc3d5ffb4e2,
    0x72be5d74f27b896f, 0x80deb1fe3b1696b1, 0x9bdc06a725c71235, 0xc19bf174cf692694,
    0xe49b69c19ef14ad2, 0xefbe4786384f25e3, 0x0fc19dc68b8cd5b5, 0x240ca1cc77ac9c65,
    0x2de92c6f592b0275, 0x4a7484aa6ea6e483, 0x5cb0a9dcbd41fbd4, 0x76f988da831153b5,
    0x983e5152ee66dfab, 0xa831c66d2db43210, 0xb00327c898fb213f, 0xbf597fc7beef0ee4,
    0xc6e00bf33da88fc2, 0xd5a79147930aa725, 0x06ca6351e003826f, 0x142929670a0e6e70,
    0x27b70a8546d22ffc, 0x2e1b21385c26c926, 0x4d2c6dfc5ac42aed, 0x53380d139d95b3df,
    0x650a73548baf63de, 0x766a0abb3c77b2a8, 0x81c2c92e47edaee6, 0x92722c851482353b,
    0xa2bfe8a14cf10364, 0xa81a664bbc423001, 0xc24b8b70d0f89791, 0xc76c51a30654be30,
    0xd192e819d6ef5218, 0xd69906245565a910, 0xf40e35855771202a, 0x106aa07032bbd1b8,
    0x19a4c116b8d2d0c8, 0x1e376c085141ab53, 0x2748774cdf8eeb99, 0x34b0bcb5e19b48a8,
    0x391c0cb3c5c95a63, 0x4ed8aa4ae3418acb, 0x5b9cca4f7763e373, 0x682e6ff3d6b2b8a3,
    0x748f82ee5defb2fc, 0x78a5636f43172f60, 0x84c87814a1f0ab72, 0x8cc702081a6439ec,
    0x90befffa23631e28, 0xa4506cebde82bde9, 0xbef9a3f7b2c67915, 0xc67178f2e372532b,
    0xca273eceea26619c, 0xd186b8c721c0c207, 0xeada7dd6cde0eb1e, 0xf57d4f7fee6ed178,
    0x06f067aa72176fba, 0x0a637dc5a2c898a6, 0x113f9804bef90dae, 0x1b710b35131c471b,
    0x28db77f523047d84, 0x32caab7b40c72493, 0x3c9ebe0a15c9bebc, 0x431d67c49c100d4c,
    0x4cc5d4becb3e42b6, 0x597f299cfc657e2a, 0x5fcb6fab3ad6faec, 0x6c44198c4a475817,
];

/// Streaming FIPS 180-4 SHA-384 hasher (`#![no_std]`).
#[derive(Clone)]
pub struct Sha384 {
    state: [u64; 8],
    buf: [u8; 128],
    buf_len: usize,
    total_len: u128,
}

impl Default for Sha384 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha384 {
    pub const fn new() -> Self {
        Self {
            state: SHA384_IV,
            buf: [0u8; 128],
            buf_len: 0,
            total_len: 0,
        }
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total_len += data.len() as u128;

        if self.buf_len > 0 {
            let need = 128 - self.buf_len;
            if data.len() < need {
                self.buf[self.buf_len..self.buf_len + data.len()].copy_from_slice(data);
                self.buf_len += data.len();
                return;
            }
            self.buf[self.buf_len..128].copy_from_slice(&data[..need]);
            let block = self.buf;
            self.compress(&block);
            self.buf_len = 0;
            data = &data[need..];
        }

        while data.len() >= 128 {
            let mut block = [0u8; 128];
            block.copy_from_slice(&data[..128]);
            self.compress(&block);
            data = &data[128..];
        }

        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    pub fn finalize(mut self) -> [u8; SHA384_DIGEST_SIZE] {
        let total_bits = self.total_len << 3;
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;

        if self.buf_len > 112 {
            self.buf[self.buf_len..128].fill(0);
            let block = self.buf;
            self.compress(&block);
            self.buf_len = 0;
        }
        self.buf[self.buf_len..112].fill(0);
        self.buf[112..128].copy_from_slice(&total_bits.to_be_bytes());
        let block = self.buf;
        self.compress(&block);

        let mut out = [0u8; SHA384_DIGEST_SIZE];
        for (i, &word) in self.state.iter().take(6).enumerate() {
            out[i * 8..(i + 1) * 8].copy_from_slice(&word.to_be_bytes());
        }
        out
    }

    fn compress(&mut self, block: &[u8; 128]) {
        let mut w = [0u64; 80];
        for (i, slot) in w.iter_mut().take(16).enumerate() {
            let off = i * 8;
            *slot = u64::from_be_bytes([
                block[off],
                block[off + 1],
                block[off + 2],
                block[off + 3],
                block[off + 4],
                block[off + 5],
                block[off + 6],
                block[off + 7],
            ]);
        }
        for i in 16..80 {
            let s0 = w[i - 15].rotate_right(1) ^ w[i - 15].rotate_right(8) ^ (w[i - 15] >> 7);
            let s1 = w[i - 2].rotate_right(19) ^ w[i - 2].rotate_right(61) ^ (w[i - 2] >> 6);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for i in 0..80 {
            let s1 = e.rotate_right(14) ^ e.rotate_right(18) ^ e.rotate_right(41);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA512_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(28) ^ a.rotate_right(34) ^ a.rotate_right(39);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        self.state[0] = self.state[0].wrapping_add(a);
        self.state[1] = self.state[1].wrapping_add(b);
        self.state[2] = self.state[2].wrapping_add(c);
        self.state[3] = self.state[3].wrapping_add(d);
        self.state[4] = self.state[4].wrapping_add(e);
        self.state[5] = self.state[5].wrapping_add(f);
        self.state[6] = self.state[6].wrapping_add(g);
        self.state[7] = self.state[7].wrapping_add(h);
    }
}

/// Compute one-shot FIPS 180-4 SHA-384 digest.
pub fn sha384(data: &[u8]) -> [u8; SHA384_DIGEST_SIZE] {
    let mut h = Sha384::new();
    h.update(data);
    h.finalize()
}

// === Public-Key DTB (`props784`) & RSA-3072 PKCS#1 v1.5 SHA-384 Verifier ===

/// Extracted RSA-3072 public-key properties from a Habana 3,144-byte public-key `.dtb`.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Rsa3072KeyProps {
    pub r_squared: [u8; RSA3072_MODULUS_SIZE],
    pub modulus: [u8; RSA3072_MODULUS_SIZE],
    pub exponent: [u8; 8],
    pub n0_inverse: u32,
    pub num_bits: u32,
}

impl core::fmt::Debug for Rsa3072KeyProps {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Rsa3072KeyProps")
            .field("num_bits", &self.num_bits)
            .field("exponent", &self.exponent_u64())
            .field("n0_inverse", &self.n0_inverse)
            .field("modulus_prefix", &&self.modulus[..8])
            .finish()
    }
}

impl Rsa3072KeyProps {
    /// Parse RSA-3072 properties from a U-Boot / Habana public-key DTB blob.
    pub fn from_dtb(dtb_bytes: &[u8]) -> Result<Self, ProtoError> {
        let view = FdtView::parse(dtb_bytes)?;
        let mut rr: Option<&[u8]> = None;
        let mut modulus: Option<&[u8]> = None;
        let mut exponent: Option<&[u8]> = None;
        let mut n0_inv: Option<&[u8]> = None;
        let mut num_bits: Option<&[u8]> = None;

        view.for_each_prop(|_path, name, val| match name {
            "rsa,r-squared" => rr = Some(val),
            "rsa,modulus" => modulus = Some(val),
            "rsa,exponent" => exponent = Some(val),
            "rsa,n0-inverse" => n0_inv = Some(val),
            "rsa,num-bits" => num_bits = Some(val),
            _ => {}
        })?;

        let rr = rr.ok_or(ProtoError::OutOfRange)?;
        let modulus = modulus.ok_or(ProtoError::OutOfRange)?;
        let exponent = exponent.ok_or(ProtoError::OutOfRange)?;
        let n0_inv = n0_inv.ok_or(ProtoError::OutOfRange)?;
        let num_bits = num_bits.ok_or(ProtoError::OutOfRange)?;

        if rr.len() != RSA3072_MODULUS_SIZE {
            return Err(ProtoError::InvalidSize {
                expected: RSA3072_MODULUS_SIZE,
                actual: rr.len(),
            });
        }
        if modulus.len() != RSA3072_MODULUS_SIZE {
            return Err(ProtoError::InvalidSize {
                expected: RSA3072_MODULUS_SIZE,
                actual: modulus.len(),
            });
        }
        if exponent.len() != 8 {
            return Err(ProtoError::InvalidSize {
                expected: 8,
                actual: exponent.len(),
            });
        }
        if n0_inv.len() != 4 {
            return Err(ProtoError::InvalidSize {
                expected: 4,
                actual: n0_inv.len(),
            });
        }
        if num_bits.len() != 4 {
            return Err(ProtoError::InvalidSize {
                expected: 4,
                actual: num_bits.len(),
            });
        }

        let mut out = Self {
            r_squared: [0u8; RSA3072_MODULUS_SIZE],
            modulus: [0u8; RSA3072_MODULUS_SIZE],
            exponent: [0u8; 8],
            n0_inverse: u32::from_be_bytes([n0_inv[0], n0_inv[1], n0_inv[2], n0_inv[3]]),
            num_bits: u32::from_be_bytes([num_bits[0], num_bits[1], num_bits[2], num_bits[3]]),
        };
        out.r_squared.copy_from_slice(rr);
        out.modulus.copy_from_slice(modulus);
        out.exponent.copy_from_slice(exponent);
        Ok(out)
    }

    #[inline]
    pub const fn exponent_u64(&self) -> u64 {
        u64::from_be_bytes(self.exponent)
    }

    /// Serialize the exact 784-byte `props784` block hashed by Gaudi2 ROM (`secureboot.c`),
    /// `ppboot`, `preboot`, and `boot-uboot`:
    /// `r_squared[384 BE] || modulus[384 BE] || exponent[8 BE] || n0_inverse[4 LE] || num_bits[4 LE]`.
    pub fn props784_bytes(&self) -> [u8; PROPS784_SIZE] {
        let mut out = [0u8; PROPS784_SIZE];
        out[0..384].copy_from_slice(&self.r_squared);
        out[384..768].copy_from_slice(&self.modulus);
        out[768..776].copy_from_slice(&self.exponent);
        out[776..780].copy_from_slice(&self.n0_inverse.to_le_bytes());
        out[780..784].copy_from_slice(&self.num_bits.to_le_bytes());
        out
    }

    /// Compute `SHA-384(props784_bytes())` matching `rom_key_hashes[0..4]`.
    pub fn props784_sha384(&self) -> [u8; SHA384_DIGEST_SIZE] {
        sha384(&self.props784_bytes())
    }

    /// Match full 48-byte `props784` SHA-384 against `ROM_KEY_HASHES[0..5]`.
    pub fn match_rom_key(&self) -> Option<usize> {
        let h = self.props784_sha384();
        ROM_KEY_HASHES.iter().position(|slot| *slot == h)
    }

    /// Match 32-byte `PSOC_SECURITY` prefix (`preboot` `FUN_1100cab0` ROM-branch compare).
    pub fn match_psoc_rom_key_32b(&self) -> Option<usize> {
        let h = self.props784_sha384();
        ROM_KEY_HASHES
            .iter()
            .position(|slot| slot[..32] == h[..32])
    }

    /// Check whether the DTB's `rsa,n0-inverse` equals `(-modulus_low32^{-1}) mod 2^32`.
    pub fn n0_inverse_consistent(&self) -> bool {
        let n_lo = u32::from_be_bytes([
            self.modulus[380],
            self.modulus[381],
            self.modulus[382],
            self.modulus[383],
        ]);
        if (n_lo & 1) == 0 {
            return false;
        }
        mont_n0_inv(n_lo) == self.n0_inverse
    }
}

// === 3072-bit Unsigned Big-Integer Montgomery Arithmetic (`[u32; 96]`, little-endian limbs) ===

const LIMBS: usize = 96; // 96 * 32 = 3072 bits

#[inline]
fn mont_n0_inv(n0: u32) -> u32 {
    // Newton-Raphson for n0^{-1} mod 2^32, then negate so n0 * n0_inv == -1 (mod 2^32).
    let mut inv: u32 = 1;
    let mut i = 0;
    while i < 5 {
        inv = inv.wrapping_mul(2u32.wrapping_sub(n0.wrapping_mul(inv)));
        i += 1;
    }
    inv.wrapping_neg()
}

fn limbs_from_be_bytes(bytes: &[u8; RSA3072_MODULUS_SIZE]) -> [u32; LIMBS] {
    let mut out = [0u32; LIMBS];
    for (i, limb) in out.iter_mut().enumerate() {
        let off = RSA3072_MODULUS_SIZE - 4 * (i + 1);
        *limb = u32::from_be_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]]);
    }
    out
}

fn limbs_to_be_bytes(limbs: &[u32; LIMBS]) -> [u8; RSA3072_MODULUS_SIZE] {
    let mut out = [0u8; RSA3072_MODULUS_SIZE];
    for (i, &limb) in limbs.iter().enumerate() {
        let off = RSA3072_MODULUS_SIZE - 4 * (i + 1);
        out[off..off + 4].copy_from_slice(&limb.to_be_bytes());
    }
    out
}

fn limbs_gte(a: &[u32; LIMBS], b: &[u32; LIMBS]) -> bool {
    for i in (0..LIMBS).rev() {
        if a[i] != b[i] {
            return a[i] > b[i];
        }
    }
    true
}

fn limbs_sub_in_place(a: &mut [u32; LIMBS], b: &[u32; LIMBS]) {
    let mut borrow: u64 = 0;
    for i in 0..LIMBS {
        let ai = a[i] as u64;
        let bi = b[i] as u64 + borrow;
        if ai >= bi {
            a[i] = (ai - bi) as u32;
            borrow = 0;
        } else {
            a[i] = ((1u64 << 32) + ai - bi) as u32;
            borrow = 1;
        }
    }
}

/// Compute `R^2 mod n` (`2^6144 mod n`) by repeated modular doubling.
fn compute_r2_mod_n(n: &[u32; LIMBS]) -> [u32; LIMBS] {
    let mut val = [0u32; LIMBS];
    val[0] = 1;
    for _ in 0..(LIMBS * 32 * 2) {
        let mut carry = 0u32;
        for limb in &mut val {
            let next_carry = *limb >> 31;
            *limb = (*limb << 1) | carry;
            carry = next_carry;
        }
        if carry != 0 || limbs_gte(&val, n) {
            limbs_sub_in_place(&mut val, n);
        }
    }
    val
}

/// CIOS Montgomery multiplication: returns `a * b * R^{-1} mod n` for `a, b < n`.
fn mont_mul(a: &[u32; LIMBS], b: &[u32; LIMBS], n: &[u32; LIMBS], n0_inv: u32) -> [u32; LIMBS] {
    let mut t = [0u32; LIMBS + 2];
    for &ai_u32 in a {
        let ai = ai_u32 as u64;
        let mut carry: u64 = 0;
        for j in 0..LIMBS {
            let prod = (t[j] as u64) + ai * (b[j] as u64) + carry;
            t[j] = prod as u32;
            carry = prod >> 32;
        }
        let sum = (t[LIMBS] as u64) + carry;
        t[LIMBS] = sum as u32;
        t[LIMBS + 1] = (sum >> 32) as u32;

        let m = t[0].wrapping_mul(n0_inv) as u64;
        let mut red_carry: u64 = ((t[0] as u64) + m * (n[0] as u64)) >> 32;
        for j in 1..LIMBS {
            let prod = (t[j] as u64) + m * (n[j] as u64) + red_carry;
            t[j - 1] = prod as u32;
            red_carry = prod >> 32;
        }
        let sum = (t[LIMBS] as u64) + red_carry;
        t[LIMBS - 1] = sum as u32;
        t[LIMBS] = t[LIMBS + 1].wrapping_add((sum >> 32) as u32);
        t[LIMBS + 1] = 0;
    }

    let mut res = [0u32; LIMBS];
    res.copy_from_slice(&t[..LIMBS]);
    if t[LIMBS] != 0 || limbs_gte(&res, n) {
        limbs_sub_in_place(&mut res, n);
    }
    res
}

/// Compute `sig^e mod n` for 3072-bit RSA public verification.
pub fn rsa3072_public_op(
    sig: &[u8; RSA3072_MODULUS_SIZE],
    key: &Rsa3072KeyProps,
) -> Option<[u8; RSA3072_MODULUS_SIZE]> {
    if key.num_bits != 3072 {
        return None;
    }
    let exp = key.exponent_u64();
    if exp < 3 || (exp & 1) == 0 {
        return None;
    }
    let n = limbs_from_be_bytes(&key.modulus);
    if (n[0] & 1) == 0 || n[LIMBS - 1] == 0 {
        return None;
    }
    let s = limbs_from_be_bytes(sig);
    if limbs_gte(&s, &n) {
        return None;
    }

    let n0_inv = mont_n0_inv(n[0]);
    let r2 = compute_r2_mod_n(&n);
    let mut one = [0u32; LIMBS];
    one[0] = 1;

    let mut base_m = mont_mul(&s, &r2, &n, n0_inv);
    let mut acc_m = mont_mul(&one, &r2, &n, n0_inv);

    let mut e = exp;
    while e > 0 {
        if (e & 1) != 0 {
            acc_m = mont_mul(&acc_m, &base_m, &n, n0_inv);
        }
        e >>= 1;
        if e > 0 {
            base_m = mont_mul(&base_m, &base_m, &n, n0_inv);
        }
    }

    let out = mont_mul(&acc_m, &one, &n, n0_inv);
    Some(limbs_to_be_bytes(&out))
}

/// DER DigestInfo prefix for SHA-384 (RFC 8017 §9.2): 19 bytes.
const PKCS1_V15_SHA384_PREFIX: [u8; 19] = [
    0x30, 0x41, 0x30, 0x0d, 0x06, 0x09, 0x60, 0x86, 0x48, 0x01, 0x65, 0x03, 0x04, 0x02, 0x02, 0x05,
    0x00, 0x04, 0x30,
];

/// Verify an RSASSA-PKCS1-v1_5 SHA-384 signature against a 3072-bit public key.
pub fn verify_rsa3072_sha384(
    digest: &[u8; SHA384_DIGEST_SIZE],
    sig: &[u8; FIT_SIGNATURE_SIZE],
    key: &Rsa3072KeyProps,
) -> bool {
    let Some(em) = rsa3072_public_op(sig, key) else {
        return false;
    };
    let mut expected = [0xFFu8; RSA3072_MODULUS_SIZE];
    expected[0] = 0x00;
    expected[1] = 0x01;
    let ps_len = RSA3072_MODULUS_SIZE - 3 - PKCS1_V15_SHA384_PREFIX.len() - SHA384_DIGEST_SIZE;
    expected[2 + ps_len] = 0x00;
    let prefix_off = 3 + ps_len;
    expected[prefix_off..prefix_off + PKCS1_V15_SHA384_PREFIX.len()]
        .copy_from_slice(&PKCS1_V15_SHA384_PREFIX);
    expected[prefix_off + PKCS1_V15_SHA384_PREFIX.len()..].copy_from_slice(digest);

    // Constant-time equality comparison.
    let mut diff = 0u8;
    for i in 0..RSA3072_MODULUS_SIZE {
        diff |= em[i] ^ expected[i];
    }
    diff == 0
}

// === Full Offline FIT + `HFIT` Verification ===

/// Detailed offline audit report for a Gaudi2 FIT / `.itb` image with optional `HFIT` footer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HfitVerifyReport {
    pub file_size: usize,
    pub fdt_totalsize: usize,
    pub padded_fit_size: usize,
    pub pad_bytes_zero: bool,
    pub fit_image_count: u32,
    pub has_in_fit_sig_node: bool,
    pub has_in_fit_sig_value: bool,
    pub in_fit_pubkey_present: bool,
    pub in_fit_pubkey_sha384: Option<[u8; SHA384_DIGEST_SIZE]>,
    pub in_fit_pubkey_rom_slot: Option<usize>,
    pub has_hfit_footer: bool,
    pub trailing_bytes_after_hfit: usize,
    pub desc_version_maj: u16,
    pub desc_version_min: u16,
    pub img_size_matches: bool,
    pub sec_version: u16,
    pub key_num: u16,
    pub modulus_prefix: [u8; 8],
    pub n0_inverse_consistent: bool,
    pub props784_sha384: [u8; SHA384_DIGEST_SIZE],
    pub rom_key_slot: Option<usize>,
    pub psoc_rom_key_slot_32b: Option<usize>,
    pub key_slot_matches_rom: bool,
    pub hfit_digest_sha384: [u8; SHA384_DIGEST_SIZE],
    pub signature_valid: bool,
}

impl HfitVerifyReport {
    /// True if the image carries a structurally valid `HFIT` footer whose RSA-3072/SHA-384
    /// signature mathematically verifies against its embedded public-key DTB.
    #[inline]
    pub const fn hfit_cryptographically_valid(&self) -> bool {
        self.has_hfit_footer
            && self.trailing_bytes_after_hfit == 0
            && self.pad_bytes_zero
            && self.desc_version_maj == FIT_SEC_DESC_VER_MAJOR
            && self.desc_version_min == FIT_SEC_DESC_VER_MINOR
            && self.img_size_matches
            && self.signature_valid
    }

    /// True if `hfit_cryptographically_valid()` AND the embedded public key hashes to
    /// `ROM_KEY_HASHES[key_num]` (accepted by fused production Gaudi2 silicon).
    #[inline]
    pub const fn accepted_by_fused_production_rom(&self) -> bool {
        self.hfit_cryptographically_valid() && self.key_slot_matches_rom
    }
}

/// Inspect and cryptographically verify a Gaudi2 FIT (`.itb`) image and its `HFIT` footer.
///
/// Mirrors `preboot` `FUN_1100e3d0` and `boot-uboot` `FUN_7ffd10337c` / `FUN_7ffd1070bc`:
/// 1. Validates the FDT header and computes `padded_fit_size = align4(fdt.totalsize)`.
/// 2. Checks whether an in-FIT `/configurations/*/signature/value` or `/images/pub-key` exists.
/// 3. If a 3,552-byte `HFIT` footer follows `padded_fit_size`, parses `HlFitSecDesc`,
///    extracts `Rsa3072KeyProps` from `desc.pub_key[3144]`, checks `props784` SHA-384 against
///    `ROM_KEY_HASHES[0..4]`, hashes `(image[..padded_fit_size + 3168] || [0u8; 384])`,
///    and verifies the RSA-3072 PKCS#1 v1.5 SHA-384 signature.
pub fn verify_hfit_image(image: &[u8]) -> Result<HfitVerifyReport, ProtoError> {
    let view = FdtView::parse(image)?;
    let summary = view.summarize()?;
    let fdt_totalsize = view.header().totalsize as usize;
    let padded_fit_size = (fdt_totalsize + 3) & !3;
    if padded_fit_size > image.len() {
        return Err(ProtoError::BufferTooSmall {
            expected: padded_fit_size,
            actual: image.len(),
        });
    }
    let pad_bytes_zero = image[fdt_totalsize..padded_fit_size].iter().all(|&b| b == 0);

    let mut has_in_fit_sig_node = false;
    let mut has_in_fit_sig_value = false;
    let mut in_fit_pubkey_bytes: Option<&[u8]> = None;

    view.for_each_prop(|path, name, val| {
        if path.len() >= 4 && path[1] == "configurations" && path[3].starts_with("signature") {
            has_in_fit_sig_node = true;
            if name == "value" && !val.is_empty() {
                has_in_fit_sig_value = true;
            }
        }
        if path.len() == 3 && path[1] == "images" && path[2] == "pub-key" && name == "data" {
            in_fit_pubkey_bytes = Some(val);
        }
    })?;

    let (in_fit_pubkey_present, in_fit_pubkey_sha384, in_fit_pubkey_rom_slot) =
        if let Some(pk) = in_fit_pubkey_bytes {
            if let Ok(props) = Rsa3072KeyProps::from_dtb(pk) {
                (true, Some(props.props784_sha384()), props.match_rom_key())
            } else {
                (true, None, None)
            }
        } else {
            (false, None, None)
        };

    let rem = image.len() - padded_fit_size;
    if rem == 0 {
        return Ok(HfitVerifyReport {
            file_size: image.len(),
            fdt_totalsize,
            padded_fit_size,
            pad_bytes_zero,
            fit_image_count: summary.fit_image_count,
            has_in_fit_sig_node,
            has_in_fit_sig_value,
            in_fit_pubkey_present,
            in_fit_pubkey_sha384,
            in_fit_pubkey_rom_slot,
            has_hfit_footer: false,
            trailing_bytes_after_hfit: 0,
            desc_version_maj: 0,
            desc_version_min: 0,
            img_size_matches: false,
            sec_version: 0,
            key_num: 0,
            modulus_prefix: [0u8; 8],
            n0_inverse_consistent: false,
            props784_sha384: [0u8; SHA384_DIGEST_SIZE],
            rom_key_slot: None,
            psoc_rom_key_slot_32b: None,
            key_slot_matches_rom: false,
            hfit_digest_sha384: [0u8; SHA384_DIGEST_SIZE],
            signature_valid: false,
        });
    }

    let desc = HlFitSecDesc::parse(&image[padded_fit_size..])?;
    let trailing_bytes_after_hfit = rem.saturating_sub(FIT_SEC_DESC_SIZE);
    let img_size_matches = (desc.img_size as usize) == padded_fit_size;

    let key = Rsa3072KeyProps::from_dtb(&desc.pub_key)?;
    let props784_sha384 = key.props784_sha384();
    let rom_key_slot = key.match_rom_key();
    let psoc_rom_key_slot_32b = key.match_psoc_rom_key_32b();
    let key_slot_matches_rom = rom_key_slot == Some(desc.key_num as usize);

    // Hash (padded_fit || descriptor_header_and_pubkey || 384 zero signature bytes).
    let mut hasher = Sha384::new();
    let sig_offset_in_desc = 24 + FIT_PUB_KEY_SIZE; // 3168
    hasher.update(&image[..padded_fit_size + sig_offset_in_desc]);
    hasher.update(&[0u8; FIT_SIGNATURE_SIZE]);
    let hfit_digest_sha384 = hasher.finalize();

    let signature_valid = verify_rsa3072_sha384(&hfit_digest_sha384, &desc.signature, &key);
    let mut modulus_prefix = [0u8; 8];
    modulus_prefix.copy_from_slice(&key.modulus[..8]);

    Ok(HfitVerifyReport {
        file_size: image.len(),
        fdt_totalsize,
        padded_fit_size,
        pad_bytes_zero,
        fit_image_count: summary.fit_image_count,
        has_in_fit_sig_node,
        has_in_fit_sig_value,
        in_fit_pubkey_present,
        in_fit_pubkey_sha384,
        in_fit_pubkey_rom_slot,
        has_hfit_footer: true,
        trailing_bytes_after_hfit,
        desc_version_maj: desc.desc_version_maj,
        desc_version_min: desc.desc_version_min,
        img_size_matches,
        sec_version: desc.sec_version,
        key_num: desc.key_num,
        modulus_prefix,
        n0_inverse_consistent: key.n0_inverse_consistent(),
        props784_sha384,
        rom_key_slot,
        psoc_rom_key_slot_32b,
        key_slot_matches_rom,
        hfit_digest_sha384,
        signature_valid,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex_to_48(s: &str) -> [u8; 48] {
        let mut out = [0u8; 48];
        let b = s.as_bytes();
        assert_eq!(b.len(), 96);
        for i in 0..48 {
            let hi = (b[2 * i] as char).to_digit(16).unwrap() as u8;
            let lo = (b[2 * i + 1] as char).to_digit(16).unwrap() as u8;
            out[i] = (hi << 4) | lo;
        }
        out
    }

    #[test]
    fn sha384_nist_fips_180_4_vectors() {
        // Empty string
        assert_eq!(
            sha384(b""),
            hex_to_48(
                "38b060a751ac96384cd9327eb1b1e36a21fdb71114be07434c0cc7bf63f6e1da274edebfe76f65fbd51ad2f14898b95b"
            )
        );
        // "abc"
        assert_eq!(
            sha384(b"abc"),
            hex_to_48(
                "cb00753f45a35e8bb5a03d699ac65007272c32ab0eded1631a8b605a43ff5bed8086072ba1e7cc2358baeca134c825a7"
            )
        );
        // 112-byte multi-block NIST vector
        let msg = b"abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu";
        assert_eq!(
            sha384(msg),
            hex_to_48(
                "09330c33f71147e83d192fc782cd1b4753111b173b3b05d22fa08086e3b0f712fcc7c71a557e2db966c3e9fa91746039"
            )
        );
        // Streaming update across awkward chunk boundaries must match one-shot.
        let mut h = Sha384::new();
        h.update(&msg[..7]);
        h.update(&msg[7..63]);
        h.update(&msg[63..111]);
        h.update(&msg[111..]);
        assert_eq!(h.finalize(), sha384(msg));
    }

    #[test]
    fn montgomery_multiply_small_identity_check() {
        // Construct a valid odd 3072-bit modulus n = 2^3071 + 0x12345 (MSB set, odd).
        let mut n = [0u32; LIMBS];
        n[LIMBS - 1] = 0x8000_0000;
        n[0] = 0x0001_2345;
        let n0_inv = mont_n0_inv(n[0]);
        assert_eq!(n[0].wrapping_mul(n0_inv), u32::MAX); // -1 mod 2^32

        let r2 = compute_r2_mod_n(&n);
        let mut one = [0u32; LIMBS];
        one[0] = 1;
        let mut a = [0u32; LIMBS];
        a[0] = 12345;
        let mut b = [0u32; LIMBS];
        b[0] = 67890;

        let a_m = mont_mul(&a, &r2, &n, n0_inv);
        let b_m = mont_mul(&b, &r2, &n, n0_inv);
        let prod_m = mont_mul(&a_m, &b_m, &n, n0_inv);
        let prod = mont_mul(&prod_m, &one, &n, n0_inv);
        assert_eq!(prod[0], 12345u32 * 67890u32);
        for &limb in &prod[1..] {
            assert_eq!(limb, 0);
        }

        // Verify rsa3072_public_op computes 3^3 mod n == 27.
        let mut sig_limbs = [0u32; LIMBS];
        sig_limbs[0] = 3;
        let key = Rsa3072KeyProps {
            r_squared: [0u8; RSA3072_MODULUS_SIZE],
            modulus: limbs_to_be_bytes(&n),
            exponent: 3u64.to_be_bytes(),
            n0_inverse: n0_inv,
            num_bits: 3072,
        };
        assert!(key.n0_inverse_consistent());
        let out = rsa3072_public_op(&limbs_to_be_bytes(&sig_limbs), &key).unwrap();
        let out_limbs = limbs_from_be_bytes(&out);
        assert_eq!(out_limbs[0], 27);
        assert!(out_limbs[1..].iter().all(|&x| x == 0));
    }
}
