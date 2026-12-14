// SPDX-License-Identifier: MIT OR Apache-2.0
//! Fixed read-only VC8000D census. The caller supplies neither offsets nor addresses.
use super::*;
use g2cf_proto::dec::vsi::{self, SynthCaps};

// Tier B: dcore0_dec0_vsi_regs.h and pcie_dec0_vsi_regs.h, relative to
// the VSI_DEC sub-block. SWREG2 is a configuration snapshot, not a fuse.
const REGISTERS: [u16; 10] = [
    vsi::SWREG0_ID,
    vsi::SWREG2_DEV_CFG,
    vsi::SWREG50_SYNTH0,
    vsi::SWREG54_SYNTH1,
    vsi::SWREG56_SYNTH2,
    vsi::SWREG57_FUSE,
    vsi::SWREG61_PP_FUSE,
    vsi::SWREG260_PP_SYNTH3,
    vsi::SWREG309_BUILD_ID,
    vsi::SWREG313_SYNTH7,
];

/// Diagnostic synthesis words as observed on one driver-enabled decoder.
/// This describes the hardware. Codec submission still requires a qualified
/// image, memory layout and completion protocol.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Synthesis {
    /// SWREG0, 2, 50, 54, 56, 57, 61, 260, 309 and 313 in that order.
    pub raw: [u32; 10],
}

impl Synthesis {
    /// Decode the advertised bits only on the supported product.
    pub fn caps(self) -> Option<SynthCaps> {
        if self.raw[0] >> 16 != u32::from(g2cf_proto::dec::VC8000D_HW_PRODUCT_ID) {
            return None;
        }
        Some(SynthCaps::from_vc8000d(
            self.raw[2],
            self.raw[3],
            self.raw[4],
            self.raw[7],
        ))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Probe {
    Irq,
    Counts,
    Synthesis,
}

impl Probe {
    pub(super) fn plan(self, core: DecCore, mask: u32, cb: u64, status: u64) -> Result<VcmdPlan> {
        let extra = if self == Self::Synthesis {
            REGISTERS.as_slice()
        } else {
            &[]
        };
        VcmdPlan::register_probe(
            core,
            mask,
            PinnedSpan::new(cb, 4096, false)?,
            PinnedSpan::new(status, 4096, true)?,
            None,
            extra,
        )
    }

    pub(super) fn prepare(self, data: &mut [u8]) -> Result<()> {
        if self == Self::Synthesis {
            if data.len() != 4096 {
                return Err(Error::BufferOwnership);
            }
            for i in 1..=REGISTERS.len() {
                data[i * 128..i * 128 + 4].copy_from_slice(&STATUS_POISON_U32.to_le_bytes());
            }
        }
        Ok(())
    }

    #[cfg(any(test, all(target_os = "linux", target_arch = "x86_64")))]
    pub(super) fn check(self, data: &[u8]) -> Result<Option<Synthesis>> {
        if data.len() != 4096 {
            return Err(Error::BufferOwnership);
        }
        let mut cursor = VcmdPlan::TARGET_ID_OFFSET + 8;
        let mut raw = [0; 10];
        let guard = |a: &[u8]| a.iter().all(|&b| b == crate::dec::GUARD_BYTE);
        if self == Self::Synthesis {
            for (i, word) in raw.iter_mut().enumerate() {
                let start = (i + 1) * 128;
                if !guard(&data[cursor..start]) {
                    return Err(Error::GuardCorrupted);
                }
                *word = g2cf_proto::read_u32_le(data, start);
                if *word == STATUS_POISON_U32 {
                    return Err(Error::Completion);
                }
                cursor = start + 4;
            }
            if raw[0] == 0 || raw[0] == u32::MAX {
                return Err(Error::Completion);
            }
        }
        if !guard(&data[cursor..]) {
            return Err(Error::GuardCorrupted);
        }
        Ok((self == Self::Synthesis).then_some(Synthesis { raw }))
    }
}
