// SPDX-License-Identifier: MIT OR Apache-2.0
//! SCAL 1.24.2 containers, HCL gaudi2_arc_host_packets.h and the same
//! clean-room section checks as g2cf-img inspect-arc. No executable loader.
use super::{Abi, Error, GuardedTag, Image, Result, Role, Source};
use g2cf_proto::{
    arc_engine::{
        ArcContainerHeader, ArcImageKind, ENGINE_ARC_CONTAINER_HDR_SIZE as HEADER,
        ENGINE_ARC_DCCM_SIZE, ENGINE_ARC_HBM_IMAGE_SIZE as HBM_BYTES, SCHED_ARC_DCCM_SIZE,
    },
    crypto::sha256,
    read_u32_le,
};

const HBM: u32 = 0x4000_0000;
const MIRROR: usize = 0x38000;
const TAG: usize = 0x80;

impl GuardedTag {
    pub(super) fn valid(self) -> bool {
        let pos = self.offset as usize;
        !matches!(self.marker, 0 | u32::MAX)
            && self.offset & 3 == 0
            && (TAG..=HBM_BYTES as usize - 16).contains(&pos)
            && (pos + 16 <= MIRROR || pos >= MIRROR + HEADER)
    }
}

impl Role {
    /// Exclusive end of the DCCM bank accessible for host controls.
    /// The scheduler wrapper is always 64 KiB, but MME-hosted
    /// schedulers expose only the lower 32 KiB to their host.
    pub const fn control_limit(self) -> u32 {
        match self {
            Self::Compute | Self::ScaleOutRecv | Self::ScaleOutSend | Self::ScaleUpRecv => {
                SCHED_ARC_DCCM_SIZE
            }
            _ => ENGINE_ARC_DCCM_SIZE,
        }
    }
}

impl Abi {
    /// Validate identity and discovery prefix placement before reading a file.
    pub fn check(self, role: Role) -> Result<()> {
        // Reserve all standard status/checkpoint registers. Firmware must
        // supply at least the eight-word discovery/sequence prefix. The
        // MME-based schedulers only expose their lower bank to the host.
        let first = match role.kind() {
            ArcImageKind::Engine => 0x424,
            ArcImageKind::Scheduler => 0x59c,
        };
        if self.magic == 0
            || self.version == 0
            || self.control_offset & 3 != 0
            || !(first..=role.control_limit() - 32).contains(&self.control_offset)
        {
            return Err(Error::Abi(role));
        }
        Ok(())
    }

    /// Four little-endian words at HBM offset `0x80`. This describes
    /// custom images. The pinned Compact MME uses a separate legacy tag.
    pub const fn words(self) -> [u32; 4] {
        [self.magic, self.version, self.caps, self.control_offset]
    }
}

impl Image {
    fn header(&self) -> ArcContainerHeader {
        let kind = self.role.kind();
        let dccm = match kind {
            ArcImageKind::Engine => ENGINE_ARC_DCCM_SIZE,
            ArcImageKind::Scheduler => SCHED_ARC_DCCM_SIZE,
        };
        ArcContainerHeader::new(kind, dccm, HBM_BYTES)
    }

    /// Exact number of bytes including the outer header.
    pub fn size(&self) -> usize {
        HEADER + self.header().dccm_size as usize + HBM_BYTES as usize
    }

    /// Verify the complete input file against an independently selected
    /// identity. Reuse this check on any private-directory readback.
    pub fn check(&self, bytes: &[u8]) -> Result<()> {
        let role = self.role;
        if bytes.len() != self.size() {
            return Err(Error::Size(role));
        }
        if sha256(bytes) != self.sha256 {
            return Err(Error::Digest(role));
        }
        let h = ArcContainerHeader::parse(bytes).map_err(|_| Error::Header(role))?;
        if h != self.header() {
            return Err(Error::Header(role));
        }
        let (dccm, hbm) = h
            .validate_sections(bytes)
            .map_err(|_| Error::Header(role))?;
        if hbm[MIRROR..MIRROR + HEADER] != bytes[..HEADER] {
            return Err(Error::Mirror(role));
        }
        // Vendor contents are already pinned by their complete hash. Do
        // not impose the clean-room initial state or vector format on them.
        if self.source == Source::Stock {
            return Ok(());
        }
        if dccm.iter().any(|&b| b != 0) {
            return Err(Error::Dccm(role));
        }
        let tag = self.guarded_tag().map_or(TAG, |t| t.offset as usize);
        for start in [0, 4] {
            let addr = read_u32_le(hbm, start);
            let off = addr.wrapping_sub(HBM) as usize;
            if addr & 1 != 0
                || !(8..HBM_BYTES as usize).contains(&off)
                || (MIRROR..MIRROR + HEADER).contains(&off)
                || (tag..tag + 16).contains(&off)
            {
                return Err(Error::Vector(role));
            }
        }
        if let Source::External(abi) = self.source {
            let words = match self.guarded_tag() {
                None => abi.words(),
                Some(t) => [t.marker, abi.magic, abi.version, !t.marker],
            };
            for (i, word) in words.into_iter().enumerate() {
                if read_u32_le(hbm, tag + i * 4) != word {
                    return Err(Error::Abi(role));
                }
            }
        }
        Ok(())
    }
}
