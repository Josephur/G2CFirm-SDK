// SPDX-License-Identifier: MIT OR Apache-2.0
//! Direct access to the Stage 5 engine control block on Linux x86-64.
//! The Gaudi 2 driver's gaudi2_user_mapped_blocks_init and gaudi2_block_mmap
//! require mapping the complete ARC DCCM. Only the ABI words are exposed.

use super::{Device, Result, check};
use g2cf_proto::arc_engine::{ENGINE_ARC_DCCM_SIZE, SCHED_ARC_DCCM_SIZE};
use g2cf_proto::tpc_indirect::{CTRL_OFFSET, Ctrl};
use std::ffi::{c_int, c_void};
use std::io;
use std::mem::{offset_of, size_of};
use std::ptr::{self, NonNull};
use std::sync::atomic::{Ordering, fence};
mod roles;
pub(super) use roles::RoleMapping;

// Gaudi 2 ARCFARM_0 has two consecutive DCCM banks in one driver block.
const SCHED_DCCM: u64 = 0x1000_007f_fce9_0000;
const SEQ: u32 = CTRL_OFFSET + offset_of!(Ctrl, seq) as u32;
const PAGE: u32 = CTRL_OFFSET + offset_of!(Ctrl, page) as u32;
const POOL_BYTES: u32 = CTRL_OFFSET + offset_of!(Ctrl, pool_bytes) as u32;
const PROT_READ: c_int = 1;
const PROT_WRITE: c_int = 2;
const MAP_SHARED: c_int = 1;

unsafe extern "C" {
    fn mmap(
        addr: *mut c_void,
        length: usize,
        prot: c_int,
        flags: c_int,
        fd: c_int,
        offset: i64,
    ) -> *mut c_void;
    fn munmap(addr: *mut c_void, length: usize) -> c_int;
}

// Exactly the 24 HL-225 TPC DCCM bases are accepted.
fn tpc_dccm(address: u64) -> bool {
    // Linux gaudi2_arc_dccm_bases, CFG_BASE + mmDCORE{0..3}_TPC{0..5}_QM_DCCM_BASE.
    (0..24).any(|rank| {
        address == 0x1000_007f_fc00_0000 + (rank / 6) * 0x20_0000 + (rank % 6) * 0x1_0000
    })
}

// Only compute eDMA blocks in this SCAL configuration.
// Tier B gaudi2_blocks.h mmDCORE{0..2}_EDMA{0..1}_QM_DCCM_BASE.
fn compute_edma_dccm(index: u32) -> Option<u64> {
    let i = u64::from(index);
    (index < g2cf_proto::edma::COMPUTE_RANKS)
        .then_some(0x1000_007f_fc1c_0000 + i / 2 * 0x20_0000 + i % 2 * 0x1_0000)
}

const _: () = {
    use g2cf_proto::edma as e;
    assert!(size_of::<e::Ctrl>() == size_of::<Ctrl>() && e::CTRL_OFFSET == CTRL_OFFSET);
    assert!(offset_of!(e::Ctrl, seq) == offset_of!(Ctrl, seq));
    assert!(offset_of!(e::Ctrl, direction) == offset_of!(Ctrl, page));
    assert!(offset_of!(e::Ctrl, pool_bytes) == offset_of!(Ctrl, pool_bytes));
};

// A word fits Ctrl and only the host publication fields are writable.
fn permitted(offset: u32, write: bool) -> bool {
    offset.is_multiple_of(4)
        && (CTRL_OFFSET..CTRL_OFFSET + size_of::<Ctrl>() as u32).contains(&offset)
        && (!write || matches!(offset, SEQ | PAGE..=POOL_BYTES))
}

/// Owns one complete driver VMA. Keep mappings local to a live session and
/// drop them before SCAL teardown. The driver pins its context until munmap.
pub(super) struct Mapping {
    base: NonNull<u32>,
    length: usize,
}

impl Mapping {
    pub(super) fn engine(dev: &Device, address: u64) -> Result<Self> {
        if dev.fd < 0 || dev.scal.is_null() || !tpc_dccm(address) {
            return Err("invalid engine DCCM mapping request".into());
        }
        Self::query(dev, address)
    }

    pub(super) fn edma(dev: &Device, index: u32) -> Result<Self> {
        let address = compute_edma_dccm(index).ok_or("not a compute eDMA engine")?;
        Self::query(dev, address)
    }

    pub(super) fn scheduler(dev: &Device) -> Result<Self> {
        Self::query(dev, SCHED_DCCM)
    }

    /// Only public HCL status fields, never the firmware's scratch space.
    pub(super) fn arc_status(
        dev: &Device,
        core: g2cf_proto::topology::ArcCore,
    ) -> Result<[u32; 6]> {
        let m = Self::query_length(dev, core.dccm(), core.mapping_bytes())?;
        let start = core.status_offset() as usize;
        // SAFETY: the fixed six-word prefix of either register block is aligned
        // and fully inside the queried DCCM. No reference aliases the device.
        Ok(std::array::from_fn(|i| unsafe {
            m.base.as_ptr().byte_add(start + i * 4).read_volatile()
        }))
    }

    /// Read only the declared discovery prefix of a selected external NIC.
    /// The owner has already checked the SCAL core-to-cluster assignment.
    pub(super) fn nic_prefix(
        dev: &Device,
        core: g2cf_proto::topology::ArcCore,
        image: &crate::firmware::Image,
    ) -> Result<Vec<u32>> {
        use crate::firmware::{Role, Source};
        let Source::External(abi) = image.source() else {
            return Err("no caller-owned NIC control block".into());
        };
        let fields = image
            .nic_discovery()
            .ok_or("missing NIC discovery metadata")?;
        if !matches!(image.role(), Role::NicScaleUp | Role::NicScaleOut)
            || !(45..=68).contains(&core.id())
            || core.mapping_bytes() != image.role().control_limit()
            || abi.check(image.role()).is_err()
            || !(8..=32).contains(&fields.words)
            || abi.control_offset > core.mapping_bytes() - fields.words * 4
        {
            return Err("invalid NIC control binding".into());
        }
        let m = Self::query_length(dev, core.dccm(), core.mapping_bytes())?;
        let start = abi.control_offset as usize;
        // SAFETY: the declared prefix is aligned and wholly within this bank.
        // No reference, mapping or writable pointer escapes.
        Ok((0..fields.words as usize)
            .map(|i| unsafe { m.base.as_ptr().byte_add(start + i * 4).read_volatile() })
            .collect())
    }

    fn query(dev: &Device, address: u64) -> Result<Self> {
        let expected = if address == SCHED_DCCM {
            SCHED_ARC_DCCM_SIZE
        } else {
            ENGINE_ARC_DCCM_SIZE
        };
        Self::query_length(dev, address, expected)
    }

    fn query_length(dev: &Device, address: u64, expected: u32) -> Result<Self> {
        if dev.fd < 0 || dev.scal.is_null() {
            return Err("invalid device".into());
        }
        let mut length = 0;
        let mut handle = 0;
        // SAFETY: the live device and allowed block identify the requested
        // engine. Both outputs have the exact widths required by hlthunk.h.
        let rc =
            unsafe { (dev.api.hlthunk_get_hw_block)(dev.fd, address, &mut length, &mut handle) };
        check("hlthunk_get_hw_block", rc)?;
        if length != expected {
            return Err(format!("ARC hardware block length {length}, expected {expected}").into());
        }
        // SAFETY: the size and opaque mmap offset came from this fd's
        // successful hardware block query. The kernel retains the context.
        unsafe { Self::map_block(dev.fd, length, handle) }
    }

    /// # Safety
    /// The handle must describe the queried block on this live device fd.
    unsafe fn map_block(fd: c_int, length: u32, handle: u64) -> Result<Self> {
        if !matches!(length, ENGINE_ARC_DCCM_SIZE | SCHED_ARC_DCCM_SIZE)
            || handle == 0
            || !handle.is_multiple_of(4096)
        {
            return Err("unexpected ARC DCCM size or mmap handle".into());
        }
        let length = length as usize;
        let offset = i64::try_from(handle)?;
        // SAFETY: pass the full block size and unchanged byte offset from
        // hlthunk_get_hw_block. No fixed mapping or pointer alias is requested.
        let addr = unsafe {
            mmap(
                ptr::null_mut(),
                length,
                PROT_READ | PROT_WRITE,
                MAP_SHARED,
                fd,
                offset,
            )
        };
        if addr as usize == usize::MAX {
            return Err(io::Error::last_os_error().into());
        }
        // Linux returns page-aligned addresses. A successful mapping at
        // address zero must still be released before rejecting it.
        let Some(base) = NonNull::new(addr.cast::<u32>()) else {
            // SAFETY: this mmap succeeded and has no other owner.
            unsafe { munmap(addr, length) };
            return Err("null ARC DCCM mapping".into());
        };
        Ok(Self { base, length })
    }

    /// The offset is in bytes from the engine's DCCM base.
    pub(super) fn read(&self, offset: u32) -> u32 {
        assert!(permitted(offset, false), "invalid ARC control read");
        // SAFETY: aligned word in the live mapping, no Rust references to MMIO.
        unsafe { self.base.as_ptr().byte_add(offset as usize).read_volatile() }
    }

    /// Write page and pool fields first, then publish seq and wait for ack.
    pub(super) fn write(&self, offset: u32, value: u32) {
        assert!(
            permitted(offset, true)
                && (self.length == ENGINE_ARC_DCCM_SIZE as usize || offset != POOL_BYTES),
            "invalid ARC control write"
        );
        if offset == SEQ {
            // The pinned host CCB is coherent write-back memory. Also order
            // any non-temporal stores chosen by memcpy before the UC doorbell.
            // SAFETY: SSE2 is part of the x86-64 runtime target.
            unsafe { std::arch::x86_64::_mm_sfence() };
            fence(Ordering::SeqCst);
        }
        // SAFETY: only aligned host-owned configuration words are permitted.
        unsafe {
            self.base
                .as_ptr()
                .byte_add(offset as usize)
                .write_volatile(value)
        }
    }
}

impl Drop for Mapping {
    fn drop(&mut self) {
        // SAFETY: this non-cloneable owner releases precisely its own mapping.
        if unsafe { munmap(self.base.as_ptr().cast(), self.length) } != 0 {
            eprintln!("ARC DCCM munmap failed: {}", io::Error::last_os_error());
        }
    }
}

// Tier B gaudi2_blocks.h DCORE0/2_MME_QM_DCCM. Restrict writes to
// the MME host-owned words, independent of the TPC control offsets.
use g2cf_proto::mme_indirect::{
    G2CF_MME_CTRL_DCCM_OFF, G2cfMmeCtrlV1,
    report::{self, PortV1},
};
pub(super) struct Mme(Mapping);

// SAFETY: this owns a process-wide driver mmap with no thread-local
// state. Moving the owner transfers exclusive access. Mme is not Sync.
// The snapshot helper accesses its mapping under the same mutex as the
// owner and is joined before the mapping and device are released.
unsafe impl Send for Mme {}
impl Mme {
    pub(super) fn open(dev: &Device, index: usize) -> Result<Self> {
        let addr = *[0x1000_007f_fc0c_0000, 0x1000_007f_fc4c_0000]
            .get(index)
            .ok_or("MME index")?;
        Mapping::query(dev, addr).map(Self)
    }

    #[cfg(test)]
    pub(super) fn from_test_fd(fd: c_int, offset: u64) -> Result<Self> {
        // SAFETY: caller supplies an open anonymous test backing file with a
        // full ENGINE_ARC_DCCM_SIZE block at `offset`.
        unsafe { Mapping::map_block(fd, ENGINE_ARC_DCCM_SIZE, offset) }.map(Self)
    }
    /// Wait for publication before reading the whole control block.
    /// The acknowledgement alone never admits any work.
    pub(super) fn ack_seq(&self) -> u32 {
        const ACK: usize = G2CF_MME_CTRL_DCCM_OFF as usize + offset_of!(G2cfMmeCtrlV1, ack_seq);
        const _: () = assert!(ACK.is_multiple_of(4) && ACK + 4 <= ENGINE_ARC_DCCM_SIZE as usize);
        // SAFETY: aligned ABI word inside the live MME engine mapping.
        unsafe { self.0.base.as_ptr().byte_add(ACK).read_volatile() }
    }

    pub(super) fn snapshot(&self) -> Result<G2cfMmeCtrlV1> {
        G2cfMmeCtrlV1::from_le_bytes(&self.snapshot_bytes()).map_err(|e| e.to_string().into())
    }

    pub(super) fn snapshot_bytes(&self) -> [u8; size_of::<G2cfMmeCtrlV1>()] {
        let mut bytes = [0; size_of::<G2cfMmeCtrlV1>()];
        for (i, dst) in bytes.chunks_exact_mut(4).enumerate() {
            // SAFETY: 32 aligned words of this MME's mapped 32 KiB block.
            let w = unsafe {
                self.0
                    .base
                    .as_ptr()
                    .add(G2CF_MME_CTRL_DCCM_OFF as usize / 4 + i)
                    .read_volatile()
            };
            dst.copy_from_slice(&w.to_le_bytes());
        }
        bytes
    }
    // Only the G2R1 owner uses these words. No offset or destination size
    // comes from the caller. Reads are aligned in the 32 KiB driver VMA.
    const PORT: usize = report::DCCM_OFF as usize;

    pub(super) fn report_port(&self) -> PortV1 {
        const _: () = assert!(
            report::DCCM_OFF.is_multiple_of(4)
                && report::DCCM_OFF as usize + report::PORT_BYTES <= ENGINE_ARC_DCCM_SIZE as usize
        );
        PortV1::from_words(std::array::from_fn(|i| {
            // SAFETY: the array covers exactly the 16 ABI words checked above.
            u32::from_le(unsafe { self.0.base.as_ptr().add(Self::PORT / 4 + i).read_volatile() })
        }))
    }

    pub(super) fn install_report_destination(&self, base: u64) {
        for (off, value) in [
            (offset_of!(PortV1, base_lo), base as u32),
            (offset_of!(PortV1, base_hi), (base >> 32) as u32),
            (offset_of!(PortV1, bytes), report::PAIR_BYTES as u32),
        ] {
            // SAFETY: only aligned, host-owned destination fields of G2R1.
            unsafe {
                self.0
                    .base
                    .as_ptr()
                    .byte_add(Self::PORT + off)
                    .write_volatile(value.to_le())
            }
        }
        fence(Ordering::SeqCst);
    }

    pub(super) fn request_report(&self, seq: u32) {
        const SEQ: usize = Mme::PORT + offset_of!(PortV1, seq);
        fence(Ordering::SeqCst);
        // SAFETY: only the host-owned, aligned G2R1 request word.
        unsafe {
            self.0
                .base
                .as_ptr()
                .byte_add(SEQ)
                .write_volatile(seq.to_le())
        }
    }

    pub(super) fn report_ack(&self) -> u32 {
        const ACK: usize = Mme::PORT + offset_of!(PortV1, ack);
        // SAFETY: aligned G2R1 acknowledgement in the same engine block.
        u32::from_le(unsafe { self.0.base.as_ptr().byte_add(ACK).read_volatile() })
    }

    pub(super) fn report_status(&self) -> u32 {
        const STATUS: usize = Mme::PORT + offset_of!(PortV1, status);
        // SAFETY: aligned G2R1 status in the same engine block.
        u32::from_le(unsafe { self.0.base.as_ptr().byte_add(STATUS).read_volatile() })
    }

    pub(super) fn publish(&self, ctrl: G2cfMmeCtrlV1) {
        let bytes = ctrl.to_le_bytes();
        const SEQ: usize = offset_of!(G2cfMmeCtrlV1, cfg_seq) / 4;
        const START: usize = offset_of!(G2cfMmeCtrlV1, mode) / 4;
        const END: usize = offset_of!(G2cfMmeCtrlV1, wd_seq_end) / 4;
        const SYNC: usize = offset_of!(G2cfMmeCtrlV1, sync_sob_lbu_addr) / 4;
        for i in (START..=END).chain([SYNC, SEQ]) {
            let value = u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap());
            if i == SEQ {
                fence(Ordering::SeqCst)
            }
            // SAFETY: only host configuration fields and final sequence in this mapping.
            unsafe {
                self.0
                    .base
                    .as_ptr()
                    .add(G2CF_MME_CTRL_DCCM_OFF as usize / 4 + i)
                    .write_volatile(value)
            }
        }
    }
}

// G2P1 is separate from the original G2M1 block and the G2R1 port.
// Only the owner of a pinned image with matching capabilities uses it.
use g2cf_proto::mme_indirect::profile as profiles;
impl Mme {
    const PROFILES: usize = profiles::DCCM_OFF as usize;

    pub(super) fn profile_port(&self) -> profiles::PortV1 {
        const _: () = assert!(
            profiles::DCCM_OFF.is_multiple_of(4)
                && profiles::DCCM_OFF as usize >= report::DCCM_OFF as usize + report::PORT_BYTES
                && profiles::DCCM_OFF as usize + profiles::PORT_BYTES
                    <= ENGINE_ARC_DCCM_SIZE as usize
        );
        profiles::PortV1::from_words(std::array::from_fn(|i| {
            // SAFETY: fixed 16-word port checked above.
            u32::from_le(unsafe {
                self.0
                    .base
                    .as_ptr()
                    .add(Self::PROFILES / 4 + i)
                    .read_volatile()
            })
        }))
    }

    pub(super) fn request_profile(&self, request: &profiles::PortV1, install: bool) {
        use profiles::PortV1 as P;
        let words = request.to_words();
        let end = if install {
            offset_of!(P, reserved)
        } else {
            offset_of!(P, flags)
        };
        // INSTALL owns words 6..14. Other requests write just the expected
        // cursor at word 6. Neither path writes reserved or firmware words.
        for i in (offset_of!(P, expected_wd_seq)..end).step_by(4) {
            // SAFETY: aligned host fields within the checked 64-byte port.
            unsafe {
                self.0
                    .base
                    .as_ptr()
                    .byte_add(Self::PROFILES + i)
                    .write_volatile(words[i / 4].to_le())
            }
        }
        fence(Ordering::SeqCst);
        // SAFETY: aligned host request word, published last.
        unsafe {
            self.0
                .base
                .as_ptr()
                .byte_add(Self::PROFILES + offset_of!(P, cmd))
                .write_volatile(request.cmd.to_le())
        }
    }

    pub(super) fn profile_ack(&self) -> u32 {
        const ACK: usize = Mme::PROFILES + offset_of!(profiles::PortV1, ack);
        // SAFETY: aligned acknowledgement in the checked port.
        u32::from_le(unsafe { self.0.base.as_ptr().byte_add(ACK).read_volatile() })
    }

    pub(super) fn profile_status(&self) -> [u32; 2] {
        use profiles::PortV1 as P;
        // SAFETY: both firmware-owned fields are aligned within the same port.
        [offset_of!(P, status), offset_of!(P, state_info)].map(|off| {
            u32::from_le(unsafe {
                self.0
                    .base
                    .as_ptr()
                    .byte_add(Self::PROFILES + off)
                    .read_volatile()
            })
        })
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_network_edma_mappings() {
        assert_eq!(compute_edma_dccm(1), Some(0x1000_007f_fc1d_0000));
        assert_eq!(compute_edma_dccm(4), Some(0x1000_007f_fc5c_0000));
        for i in [5, 6, 7, 8, u32::MAX] {
            assert_eq!(compute_edma_dccm(i), None);
        }
    }

    #[test]
    fn only_six_tpcs_in_each_of_four_dcores() {
        let first = 0x1000_007f_fc00_0000;
        for dcore in 0..=4 {
            for slot in 0..32 {
                let address = first + dcore * 0x20_0000 + slot * 0x1_0000;
                assert_eq!(tpc_dccm(address), dcore < 4 && slot < 6);
                assert!(!tpc_dccm(address + 4));
                assert!(!tpc_dccm(address + 0x8000));
            }
        }
        for invalid in [0, first - 1, 0xfc00_0000, u64::MAX] {
            assert!(!tpc_dccm(invalid));
        }
    }

    #[test]
    fn access_policy_covers_every_byte_of_the_mapping() {
        for off in (0..=0x8000).chain([u32::MAX - 3, u32::MAX]) {
            assert_eq!(
                permitted(off, false),
                (0x3000..0x3080).step_by(4).any(|n| n == off)
            );
            assert_eq!(
                permitted(off, true),
                matches!(off, 0x3020 | 0x3028 | 0x302c | 0x3030 | 0x3034)
            );
        }
    }

    #[test]
    fn shared_mapping_uses_byte_offsets_and_only_publishes_host_words() {
        use std::fs::File;
        use std::os::fd::{AsRawFd, FromRawFd};
        use std::os::unix::fs::FileExt;

        unsafe extern "C" {
            fn memfd_create(name: *const std::ffi::c_char, flags: u32) -> c_int;
        }
        // SAFETY: a fresh anonymous file backs the test, with no device access.
        let fd = unsafe { memfd_create(c"tpc-control-test".as_ptr(), 1) };
        assert!(fd >= 0);
        // SAFETY: this test owns the sole returned file descriptor.
        let file = unsafe { File::from_raw_fd(fd) };
        file.set_len(4096 + u64::from(ENGINE_ARC_DCCM_SIZE))
            .unwrap();
        file.write_all_at(&123u32.to_le_bytes(), 4096 + 0x3024)
            .unwrap();
        // SAFETY: the file owns a full read/write block at this byte offset
        // and stays open with a fixed length for the mapping's lifetime.
        let m = unsafe { Mapping::map_block(file.as_raw_fd(), 0x8000, 4096) }.unwrap();
        assert_eq!(m.read(0x3024), 123);
        for off in [0x3028, 0x302c, 0x3030, 0x3034, 0x3020] {
            m.write(off, off);
            assert_eq!(m.read(off), off);
        }
        drop(m);
        file.set_len(4096 + u64::from(SCHED_ARC_DCCM_SIZE)).unwrap();
        // SAFETY: the backing now spans both scheduler banks.
        let sched =
            unsafe { Mapping::map_block(file.as_raw_fd(), SCHED_ARC_DCCM_SIZE, 4096) }.unwrap();
        assert_eq!(sched.read(0x3024), 123);
        assert!(std::panic::catch_unwind(|| sched.write(0x3034, 0)).is_err());
        drop(sched);
        let mut bytes = [0; 24];
        file.read_exact_at(&mut bytes, 4096 + 0x3020).unwrap();
        assert_eq!(
            bytes,
            [0x3020u32, 123, 0x3028, 0x302c, 0x3030, 0x3034]
                .map(u32::to_le_bytes)
                .as_flattened()
        );

        file.set_len(4096 + u64::from(ENGINE_ARC_DCCM_SIZE))
            .unwrap();
        // SAFETY: same anonymous file, with a full engine block again.
        let m =
            unsafe { Mapping::map_block(file.as_raw_fd(), ENGINE_ARC_DCCM_SIZE, 4096) }.unwrap();
        let mme = Mme(m);
        // Emulate firmware acknowledging a different generation. A host
        // publication must never write ack_seq or consume cfg_seq as ack.
        let ack_off = 4096 + u64::from(G2CF_MME_CTRL_DCCM_OFF) + 0x48;
        file.write_all_at(&17u32.to_le_bytes(), ack_off).unwrap();
        mme.publish(G2cfMmeCtrlV1 {
            cfg_seq: 18,
            ..Default::default()
        });
        assert_eq!(mme.ack_seq(), 17);
        file.write_all_at(&18u32.to_le_bytes(), ack_off).unwrap();
        assert_eq!(mme.ack_seq(), 18);
        assert_eq!(mme.snapshot().unwrap().ack_seq, 18);
        let original = mme.snapshot().unwrap();
        let pattern: [u32; 18] = std::array::from_fn(|i| 0x1111_0000 + i as u32);
        let offset = 4096 + u64::from(report::DCCM_OFF) - 4;
        file.write_all_at(pattern.map(u32::to_le_bytes).as_flattened(), offset)
            .unwrap();
        let mut want = pattern;
        mme.install_report_destination(0x1001_6000_5200_1800);
        want[5..8].copy_from_slice(&[0x5200_1800, 0x1001_6000, 512]);
        assert_eq!(
            mme.report_port(),
            PortV1::from_words(want[1..17].try_into().unwrap())
        );
        mme.request_report(18);
        want[3] = 18;
        assert_eq!(mme.report_ack(), want[4]);
        assert_eq!(mme.report_status(), want[8]);
        let mut observed = [0; 72];
        file.read_exact_at(&mut observed, offset).unwrap();
        assert_eq!(observed, want.map(u32::to_le_bytes).as_flattened());
        assert_eq!(
            mme.snapshot().unwrap().to_le_bytes()[..124],
            original.to_le_bytes()[..124]
        );
        drop(mme);
    }
}
