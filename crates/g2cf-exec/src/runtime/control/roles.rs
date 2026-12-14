// SPDX-License-Identifier: MIT OR Apache-2.0
//! A complete DCCM mapping with short, role-specific host permissions.
//! No arbitrary address or register access is exposed to a caller.
use super::{Device, Mapping, Ordering, Result, fence};
use g2cf_proto::{collective as c, network as n, pdma as p, rot as r, topology::ArcCore};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Access {
    Read,
    Write,
    Publish,
}

fn permitted(core: ArcCore, off: u32, words: usize, access: Access) -> bool {
    use Access::*;
    matches!(
        (core.id(), access, off, words),
        (1..=5 | 38..=44, Read, 0x3000, 32)
            | (1..=5 | 38..=40, Read | Write, 0x3100, 32)
            | (1..=5 | 38..=40, Publish, 0x3024, 1)
            | (1..=5, Write, 0x3020 | 0x302c, 1)
            | (1..=5, Read | Write, c::PACKET, c::MAX_WORDS)
            | (1..=5, Publish, 0x3018, 1)
            | (38..=40, Read, n::PACKET, 63)
            | (38..=40, Read, n::RESULT, 32)
            | (38..=40, Publish, 0x3030 | n::COPY_CTRL, 1)
            | (38..=40, Read, n::COPY_CTRL, 16)
            | (38..=40, Read, n::COPY_CREDITS, 8)
            | (38..=40, Read | Write, n::COPY_LEASE, 16)
            | (38..=40, Read, 0x3e00, 8 | 17)
            | (38..=40, Read, n::LOCAL_SLOT, 1)
            | (41..=44, Publish, 0x3020, 1)
            // Isolated stock PDMA test, read the owner's Q0 around a
            // known transfer. No write or publish access to queue data.
            | (41, Read, 0x1140, 64 | 512)
            | (42, Read, 0x1e48, 64 | 512)
            | (41, Read, 0x11a0, 18)
            | (42, Read, 0x1ea8, 18)
            | (41..=42, Read | Write, 0x3028, 4)
            | (41..=42, Read | Write, p::LEASE_OFFSET, 32)
            | (
                43..=44,
                Read | Write,
                r::BIND_OFFSET | r::REQUEST_OFFSET,
                16
            )
            | (43..=44, Read, r::BOOT_OFFSET, r::BOOT_WORDS)
            | (43..=44, Read, r::PACKET_OFFSET, 122)
    )
}

const _: () = {
    use core::mem::{offset_of, size_of};
    assert!(c::CTRL == n::CTRL && c::CTRL == 0x3000 && c::OWNER == n::OWNER && c::OWNER == 0x3100);
    assert!(offset_of!(c::Ctrl, bind) == 36 && offset_of!(n::Ctrl, bind) == 36);
    assert!(offset_of!(c::Ctrl, mode) == 32 && offset_of!(c::Ctrl, words) == 44);
    assert!(offset_of!(c::Ctrl, seq) == 24 && offset_of!(n::Ctrl, release) == 48);
    assert!(offset_of!(n::CopyCtrl, arm) == 0);
    assert!(p::CTRL_OFFSET == 0x3000 && r::CTRL_OFFSET == 0x3000);
    assert!(size_of::<p::Ctrl>() == 128 && size_of::<r::Ctrl>() == 128);
    assert!(offset_of!(p::Ctrl, seq) == 32 && offset_of!(r::Ctrl, seq) == 32);
    assert!(offset_of!(p::Ctrl, mode) == 40 && offset_of!(p::Ctrl, default_chunk) == 52);
};

pub(in crate::runtime) struct RoleMapping {
    map: Mapping,
    core: ArcCore,
}

impl RoleMapping {
    pub(in crate::runtime) fn open(dev: &Device, core: ArcCore) -> Result<Self> {
        if !permitted(core, 0x3000, 32, Access::Read) {
            return Err("unsupported role mapping".into());
        }
        let map = Mapping::query_length(dev, core.dccm(), core.mapping_bytes())?;
        Ok(Self { map, core })
    }

    pub(in crate::runtime) fn read<const N: usize>(&self, offset: u32) -> [u32; N] {
        assert!(permitted(self.core, offset, N, Access::Read));
        // SAFETY: the range is an exact allowlisted, word-aligned DCCM object.
        core::array::from_fn(|i| unsafe {
            self.map
                .base
                .as_ptr()
                .byte_add(offset as usize + 4 * i)
                .read_volatile()
        })
    }
    pub(in crate::runtime) fn write(&self, offset: u32, words: &[u32]) {
        assert!(permitted(self.core, offset, words.len(), Access::Write));
        for (i, &value) in words.iter().enumerate() {
            // SAFETY: the checked ABI subrange is writable by the host.
            unsafe {
                self.map
                    .base
                    .as_ptr()
                    .byte_add(offset as usize + 4 * i)
                    .write_volatile(value)
            }
        }
    }
    pub(in crate::runtime) fn publish(&self, offset: u32, seq: u32) {
        assert!(permitted(self.core, offset, 1, Access::Publish) && seq != 0);
        // SAFETY: SSE2 is part of x86-64. Order all previous host copies,
        // including non-temporal stores, before this aligned doorbell.
        unsafe { std::arch::x86_64::_mm_sfence() };
        fence(Ordering::SeqCst);
        // SAFETY: publication accepts exactly the host-owned word for this role.
        unsafe {
            self.map
                .base
                .as_ptr()
                .byte_add(offset as usize)
                .write_volatile(seq)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn requests_for_other_cores_offsets_and_sizes_are_denied() {
        use Access::*;
        for id in (0..69).filter(|&i| i != 30) {
            let core = ArcCore::new(id).unwrap();
            assert_eq!(permitted(core, 0x3020, 1, Publish), (41..=44).contains(&id));
            let scheduler = (1..=5).contains(&id);
            let engine = (38..=40).contains(&id);
            assert_eq!(permitted(core, 0x3020, 1, Write), scheduler);
            assert_eq!(permitted(core, 0x3024, 1, Publish), scheduler || engine);
            assert_eq!(permitted(core, n::COPY_CTRL, 1, Publish), engine);
            assert_eq!(permitted(core, n::COPY_LEASE, 16, Write), engine);
            assert_eq!(permitted(core, n::COPY_CREDITS, 8, Read), engine);
            assert_eq!(permitted(core, c::PACKET, 64, Write), scheduler);
            assert!(!permitted(core, 0x3e00, 12, Write));
            for len in [8, 17] {
                assert_eq!(permitted(core, 0x3e00, len, Read), (38..=40).contains(&id));
                assert!(!permitted(core, 0x3e00, len, Write));
            }
            assert!(!permitted(core, 0x3e00, 18, Read));
            assert_eq!(permitted(core, n::LOCAL_SLOT, 1, Read), engine);
            assert!(!permitted(core, n::LOCAL_SLOT, 2, Read));
            assert!(!permitted(core, n::LOCAL_SLOT, 1, Write));
            assert!(!permitted(core, n::LOCAL_SLOT, 1, Publish));
            if id >= 45 {
                assert!(!permitted(core, n::CTRL, 32, Read));
            }
            assert!(!permitted(core, 0x3000, 32, Write));
            assert!(!permitted(core, 0x3080, 32, Read));
            assert!(!permitted(core, 0x3104, 16, Write));
            assert!(!permitted(core, 0x3100, 17, Write));
            assert_eq!(permitted(core, 0x3140, 16, Write), (43..=44).contains(&id));
            assert_eq!(permitted(core, 0x3028, 4, Write), (41..=42).contains(&id));
            for (off, owner) in [(0x1140, 41), (0x1e48, 42)] {
                assert_eq!(permitted(core, off, 512, Read), id == owner);
                assert_eq!(permitted(core, off, 64, Read), id == owner);
                assert_eq!(permitted(core, off + 96, 18, Read), id == owner);
                assert!(!permitted(core, off + 96, 18, Write));
                assert!(!permitted(core, off + 96, 1, Publish));
                assert!(!permitted(core, off + 96, 19, Read));
                assert!(!permitted(core, off + 92, 18, Read));
                assert!(!permitted(core, off, 64, Write));
                assert!(!permitted(core, off + 4, 64, Read));
                assert!(!permitted(core, off, 512, Write));
                assert!(!permitted(core, off, 1, Publish));
                assert!(!permitted(core, off + 4, 512, Read));
                assert!(!permitted(core, off, 513, Read));
            }
            assert!(!permitted(core, 0x1000, 512, Read));
        }
    }
}
