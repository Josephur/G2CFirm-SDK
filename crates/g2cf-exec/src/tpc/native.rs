// SPDX-License-Identifier: MIT OR Apache-2.0
//! Offline Gaudi 2 VLIW generation. See [`bf16`] for reductions, RMSNorm
//! and activations, and [`quant`] for mixed formats, group scales and dots.
//! [`Plan`] below takes one input and one output tensor.
//! Each logical row is one 256-byte vector. Row counts and pitches are
//! checked separately at binding time. No device, compiler or SDK is used.
//!
//! The pointwise instruction subset is intentionally small. The only MMIO
//! sequence reads KERNEL_CONFIG and sets its IRF32 bit. No general loads,
//! raw writes, lookup tables, jumps or arbitrary instruction input.
//!
//! # Example
//!
//! Build a complete launch offline from caller-owned spans. Keep the
//! returned image immutable in its own aligned 64 KiB code window. The
//! last box has eight rows, exactly one unrolled group.
//!
//! ```
//! use g2cf_exec::{arena::Span, kernel::Kernel, packets::PacketError,
//!     tpc::{Cache, IndexSpace, Launch, Tensor, native::{Plan, Pointwise}}};
//!
//! fn prepare(owned: &[Span], code: Span, x: Span, y: Span)
//!     -> Result<(Vec<u8>, Launch), PacketError>
//! {
//!     let plan = Plan { kernel: Pointwise::Bf16AddMul, unroll: 8 };
//!     let text = plan.emit()?;
//!     let kernel = plan.authenticate(Kernel::binary(&text)?)?;
//!     let views = [Tensor::dense(x, &[128, 512])?, Tensor::dense(y, &[128, 512])?];
//!     let space = IndexSpace {
//!         base: [0; 5], grid: [1, 512, 1, 1, 1],
//!         box_size: [1, 24, 1, 1, 1], first_tpc: 0,
//!     };
//!     let launch = kernel.launch(owned, code, &views, &[0x3fa0, 0xbfc0],
//!                                space, Cache::Prefetch)?;
//!     Ok((kernel.image(), launch))
//! }
//! ```

pub mod bf16;
mod bind;
pub mod compiler;
pub mod quant;
pub mod reduce;
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub(crate) use bind::pin;
mod decode;
mod encode;
mod schedule;
#[cfg(test)]
mod tests;

use crate::packets::PacketError as Error;
use g2cf_proto::crypto::sha384;

// Two specific uncompressed add images stalled the first completion on
// Gaudi 2. Refuse these even under a separately supplied KernelSpec.
// This makes no claim about other custom code.
const STALLED: [[u8; 48]; 2] = [
    [
        0xee, 0xd5, 0x66, 0x7c, 0xe6, 0x2b, 0x70, 0x2a, 0x4c, 0x37, 0xde, 0xcb, 0x3f, 0xc7, 0x71,
        0xbd, 0xe0, 0xf0, 0x57, 0xb0, 0x18, 0xd2, 0xbf, 0xe6, 0xa0, 0x56, 0x85, 0x28, 0xf2, 0x91,
        0xf9, 0x37, 0x26, 0xa8, 0x8a, 0xbe, 0x32, 0x76, 0x7f, 0xdb, 0xfe, 0x5e, 0xe2, 0xb5, 0xb1,
        0xb0, 0x3d, 0x21,
    ],
    [
        0x5b, 0x00, 0x93, 0x8d, 0xe6, 0xe1, 0x34, 0x12, 0xab, 0x00, 0xe0, 0x7b, 0x5a, 0xc8, 0xd7,
        0x6c, 0x5a, 0x86, 0xeb, 0x25, 0x0f, 0x0b, 0x28, 0x90, 0x8e, 0xd8, 0xac, 0xd4, 0x4f, 0xc8,
        0xa0, 0x7a, 0xa9, 0x30, 0x12, 0xcd, 0x41, 0x44, 0xff, 0x11, 0x03, 0x6e, 0x5b, 0x5a, 0x34,
        0xfb, 0xbe, 0x22,
    ],
];

// Retire both native eight-row activation pairs. One image in each
// pair failed an exhaustive digest on HL-225. This also blocks the
// companion images under custom pins.
const RETIRED: [[u8; 48]; 4] = [
    [
        0x63, 0x5b, 0xe4, 0x3a, 0xb7, 0x9c, 0x1d, 0x13, 0xca, 0x92, 0xc7, 0x02, 0x07, 0x6f, 0x08,
        0x91, 0x61, 0x75, 0x61, 0xa5, 0xc2, 0x0d, 0x14, 0x03, 0xb7, 0x4e, 0xdb, 0x15, 0x23, 0x76,
        0xfe, 0x06, 0x90, 0x3b, 0x5d, 0x3e, 0x91, 0x23, 0x0f, 0xee, 0xc0, 0x92, 0x60, 0x1e, 0xa9,
        0xce, 0x52, 0x48,
    ],
    [
        0x6c, 0x92, 0x8c, 0x2f, 0xa3, 0x02, 0x2b, 0xf1, 0x83, 0xd2, 0x0b, 0xb0, 0xa0, 0x7f, 0x7e,
        0xdf, 0xb2, 0x38, 0xf1, 0xa8, 0xd4, 0xe8, 0x1a, 0xe3, 0xf1, 0x8b, 0x67, 0x80, 0x68, 0x2c,
        0x7a, 0x72, 0x57, 0x13, 0x94, 0x4e, 0x56, 0x96, 0xe9, 0xd3, 0xfc, 0x6a, 0xc6, 0x39, 0x29,
        0xfc, 0x1c, 0x4d,
    ],
    [
        0xdb, 0x2e, 0x95, 0xd9, 0xcc, 0x3e, 0x5c, 0xe5, 0x9e, 0xde, 0x51, 0x0f, 0x00, 0x91, 0x1d,
        0x2b, 0x0a, 0x7f, 0x3f, 0x9b, 0x7b, 0xb7, 0x27, 0x1a, 0x4c, 0xce, 0x04, 0xdd, 0xf2, 0x87,
        0xc4, 0xff, 0x3e, 0x24, 0x37, 0x6e, 0x95, 0x29, 0x38, 0xae, 0x13, 0x30, 0xf8, 0x55, 0xab,
        0xdf, 0xcb, 0xf8,
    ],
    [
        0xc1, 0xd5, 0x18, 0x8c, 0xd0, 0x3d, 0x5a, 0xfc, 0x03, 0x5a, 0x1d, 0x40, 0x4f, 0xe6, 0x7e,
        0x94, 0x5b, 0x2e, 0x29, 0x2e, 0x03, 0x24, 0x91, 0x61, 0xef, 0x4d, 0x1f, 0x73, 0xf6, 0x23,
        0xdd, 0x77, 0xdb, 0x1c, 0x5c, 0xcb, 0x60, 0x4b, 0x84, 0xff, 0xf1, 0x40, 0x84, 0x13, 0x08,
        0x8d, 0xcc, 0x78,
    ],
];

// KernelSpec pins the caller's raw text. Extra zero words at the end
// change that pin but leave exactly the same 64 KiB instruction image.
pub(super) fn excluded(text: &[u8], digest: &[u8; 48]) -> bool {
    let blocked = |d| STALLED.contains(d) || RETIRED.contains(d);
    if blocked(digest) {
        return true;
    }
    let padding = text
        .rchunks_exact(32)
        .take_while(|w| **w == [0; 32])
        .count()
        * 32;
    padding > 0 && blocked(&sha384(&text[..text.len() - padding]))
}

type Result<T> = std::result::Result<T, Error>;

/// The two operations in a chain execute in order. BF16 rounds after each.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pointwise {
    /// 128 BF16 lanes copied bitwise.
    Bf16Copy,
    /// 128 BF16 lanes plus the BF16 scalar in SRF0.
    Bf16Add,
    /// BF16 add with SRF0, then BF16 multiply with SRF1.
    Bf16AddMul,
    /// 64 raw words XOR SRF0, then wrapping addition of SRF1.
    U32XorAdd,
}

// Fully expanded words exist only for independent offline unit checks.
// Device images always require the canonical packed entry and schedule.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Packing {
    #[cfg(test)]
    Full,
    Paired,
}

/// A single hardware loop over the second tensor dimension. Each rank
/// needs a whole number of unrolled groups. Use 1 for arbitrary row tails.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plan {
    pub kernel: Pointwise,
    /// Supported group widths are 1, 2, 4 and 8.
    pub unroll: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Report {
    pub text_bytes: usize,
    pub paired_words: usize,
    pub loop_bundles: usize,
    pub loop_nops: usize,
    pub vector_registers: u8,
}

impl Plan {
    /// Generate linked, position-independent raw text, independently decode
    /// it and check both control flow and register dependencies. Generation
    /// alone grants no permission to execute a binary.
    pub fn emit(self) -> Result<Vec<u8>> {
        let code = schedule::lower(self)?;
        let text = encode::emit(&code, Packing::Paired)?;
        self.verify(&text)?;
        Ok(text)
    }

    /// Accept only the exact canonical schedule for this plan. Independently
    /// parse both encodings before comparing with the deterministic lowering.
    pub fn verify(self, text: &[u8]) -> Result<Report> {
        let expected = schedule::lower(self)?;
        let (parsed, report) = decode::check(self, text)?;
        if report.paired_words == 0
            || parsed != expected
            || encode::emit(&expected, Packing::Paired)? != text
            || sha384(text) != self.pin()?
            || super::scan::needs_h6(text)?
        {
            return Err(Error::Job);
        }
        super::hazard::none(text)?;
        Ok(report)
    }
}

// Register classes are distinct even where their ISA numbers overlap.
// Row r has coordinate I(2+r). I3 holds the end during setup.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Row(u8);
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Vrf(u8);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Load {
    Event,
    Config(u8),
    Clear(Row),
    Bias,
    Counter,
    Tensor(Row, Vrf),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Scalar {
    Compatibility(u8),
    End,
    ReadStart(u8),
    ReadEnd(u8),
    Coordinate(Row),
    Halt,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Alu {
    AddBf16(Vrf),
    MulBf16,
    Xor32,
    Add32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Vector {
    Splat(u8),
    Apply(Alu, Vrf),
    Halt,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Bundle {
    load: Option<Load>,
    scalar: Option<Scalar>,
    vector: Option<Vector>,
    store: Option<Store>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Store {
    Invalidate,
    Config(u8),
    Tensor(Row, Vrf),
}

const HALT: Bundle = Bundle {
    load: None,
    scalar: Some(Scalar::Halt),
    vector: Some(Vector::Halt),
    store: None,
};

#[derive(Debug, PartialEq, Eq)]
struct Code {
    setup: Vec<Bundle>,
    start: u8,
    step: u8,
    body: Vec<Bundle>,
}
