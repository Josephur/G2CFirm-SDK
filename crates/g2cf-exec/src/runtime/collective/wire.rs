// SPDX-License-Identifier: MIT OR Apache-2.0
//! Only the fixed, all-u32 G2C1 and G2N1 wire objects cross this boundary.
use super::{RoleMapping, c, n};

macro_rules! read_wire {
    ($name:ident, $ty:ty, $offset:expr, $size:literal) => {
        pub(super) fn $name(map: &RoleMapping) -> $ty {
            // SAFETY: each listed repr(C) type contains only u32 and arrays
            // of u32. All bit patterns are valid, size checked by transmute.
            unsafe { std::mem::transmute::<[u32; $size], $ty>(map.read($offset)) }
        }
    };
}
read_wire!(scheduler, c::Ctrl, c::CTRL, 32);
read_wire!(engine, n::Ctrl, n::CTRL, 32);
read_wire!(record, n::Record, n::RESULT, 32);
read_wire!(owner, n::Owner, n::OWNER, 32);
read_wire!(lease, n::CopyLease, n::COPY_LEASE, 16);
read_wire!(status, n::CopyCtrl, n::COPY_CTRL, 16);
read_wire!(credits, n::CopyCredits, n::COPY_CREDITS, 8);

pub(super) fn owner_words(owner: n::Owner) -> [u32; 32] {
    // SAFETY: 17 u32 fields and 15 reserved u32 words, no padding.
    unsafe { std::mem::transmute::<n::Owner, [u32; 32]>(owner) }
}
pub(super) fn lease_words(lease: n::CopyLease) -> [u32; 16] {
    // SAFETY: 4 u32 fields and 12 reserved u32 words, no padding.
    unsafe { std::mem::transmute::<n::CopyLease, [u32; 16]>(lease) }
}
