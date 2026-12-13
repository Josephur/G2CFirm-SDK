// SPDX-License-Identifier: MIT OR Apache-2.0
//! Offline Gaudi 2 VLIW generation for one input and one output tensor.
//! Each logical row is one 256-byte vector. Row counts and pitches are
//! checked separately at binding time. No device, compiler or SDK is used.
//!
//! The emitted instruction subset is intentionally small. The only MMIO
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

mod bind;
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

// KernelSpec pins the caller's raw text. Extra zero words at the end
// change that pin but leave exactly the same 64 KiB instruction image.
pub(super) fn known_stall(text: &[u8], digest: &[u8; 48]) -> bool {
    if STALLED.contains(digest) {
        return true;
    }
    let padding = text
        .rchunks_exact(32)
        .take_while(|w| **w == [0; 32])
        .count()
        * 32;
    padding > 0 && STALLED.contains(&sha384(&text[..text.len() - padding]))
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
