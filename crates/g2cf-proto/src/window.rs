// SPDX-License-Identifier: MIT OR Apache-2.0
//! Pinned device VA windows. Tier B gaudi2.h and gaudi2_reg_map.h.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct Window {
    pub base: u64,
    pub bytes: u32,
    pub alignment: u32,
}

impl Window {
    pub fn valid(self, kind: u32) -> bool {
        let Some(end) = self.base.checked_add(self.bytes.into()) else {
            return false;
        };
        self.bytes != 0
            && self.alignment >= 128
            && self.alignment.is_power_of_two()
            && self.base.is_multiple_of(self.alignment.into())
            && match kind {
                0 => self.base >= 0x1001_6000_0000_0000 && end <= 0x1001_6100_0000_0000,
                1 => {
                    self.base >= crate::mem_map::SRAM_BASE_ADDR
                        && end <= crate::mem_map::SRAM_BASE_ADDR + crate::mem_map::SRAM_SIZE
                }
                _ => false,
            }
    }
    pub fn contains(self, base: u64, n: u32) -> bool {
        self.alignment != 0
            && n > 0
            && base.is_multiple_of(self.alignment.into())
            && n <= self.bytes
            && base
                .checked_sub(self.base)
                .is_some_and(|off| off <= u64::from(self.bytes - n))
    }
    pub(crate) fn words(self) -> [u32; 4] {
        [
            self.base as u32,
            (self.base >> 32) as u32,
            self.bytes,
            self.alignment,
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn full_span_rejects_host_and_overflow() {
        assert_eq!(core::mem::size_of::<Window>(), 16);
        let w = Window {
            base: 0x1001_6000_ffff_ff80,
            bytes: 256,
            alignment: 128,
        };
        assert!(w.valid(0) && w.contains(w.base + 128, 128));
        assert!(!w.contains(w.base + 128, 129));
        assert!(
            !Window {
                base: 0xfff0_7800_9000_0000,
                ..w
            }
            .valid(2)
        );
        assert!(
            !Window {
                base: u64::MAX - 127,
                ..w
            }
            .valid(0)
        );
    }
}
