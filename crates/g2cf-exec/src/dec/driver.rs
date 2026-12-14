// SPDX-License-Identifier: MIT OR Apache-2.0
//! Driver-mediated Linux `habanalabs` UAPI integration for Gaudi 2 DEC.
//!
//! Offline-safe by default: importing this module never opens `/dev/accel` or
//! executes ioctls. Live execution requires an explicit [`linux::LinuxHabanalabsDriver::open`]
//! call AND enforces [`CapabilityLevel::RegisterProbe`] before writing a
//! single MMIO register.
//!
//! UAPI provenance (`include/uapi/drm/habanalabs_accel.h`, `common/decoder.c`,
//! `common/command_submission.c:3699-3776`, `common/memory.c:2918`,
//! `hl-thunk-open/tests/common/tc.c`):
//! - `DRM_IOCTL_HL_INFO    = 0xC018_6440` (`HL_INFO_HW_IP_INFO = 0`)
//! - `DRM_IOCTL_HL_WAIT_CS = 0xC038_6443` (`HL_WAIT_CS_FLAGS_INTERRUPT = 0x2`)
//! - `DRM_IOCTL_HL_MEMORY  = 0xC028_6444` (`HL_MEM_OP_MAP = 2`, `UNMAP = 3`, `MAP_BLOCK = 4`)

use crate::dec::{Error, PinnedSpan, Result, STATUS_POISON_U32, VcmdPlan};
use g2cf_proto::dec::fault::{CompletionReport, IrqClassification, WorkState};
use g2cf_proto::dec::vcmd;
use g2cf_proto::dec::{CapabilityLevel, DEC_FULL_MASK, DEFAULT_TIMEOUT_CYCLES, DecCore};

mod registers;
use registers::Probe;
pub use registers::Synthesis;

#[cfg(test)]
mod tests;

// Exact Linux x86_64/LP64 DRM/habanalabs ioctl numbers (Tier B verified against UAPI).
pub const DRM_IOCTL_HL_INFO: u64 = 0xC018_6440;
pub const DRM_IOCTL_HL_WAIT_CS: u64 = 0xC038_6443;
pub const DRM_IOCTL_HL_MEMORY: u64 = 0xC028_6444;

pub const HL_INFO_HW_IP_INFO: u32 = 0;
pub const HL_MEM_OP_MAP: u32 = 2;
pub const HL_MEM_OP_UNMAP: u32 = 3;
pub const HL_MEM_OP_MAP_BLOCK: u32 = 4;
pub const HL_MEM_USERPTR: u32 = 0x4;

pub const HL_WAIT_CS_FLAGS_INTERRUPT: u32 = 0x2;
pub const HL_WAIT_CS_STATUS_COMPLETED: u32 = 0;
pub const HL_WAIT_CS_STATUS_BUSY: u32 = 1;
pub const HL_WAIT_CS_STATUS_TIMEDOUT: u32 = 2;
pub const HL_WAIT_CS_STATUS_ABORTED: u32 = 3;

/// Gaudi 2 PCI device IDs (`habanalabs_drv.c:572-573`: `PCI_IDS_GAUDI2`, `PCI_IDS_GAUDI2_HL_288`).
pub const GAUDI2_PCI_IDS: [u32; 2] = [0x1020, 0x1021];

/// Driver-discovered DEC capability summary from `HL_INFO_HW_IP_INFO`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceDecInfo {
    pub device_id: u32,
    pub decoder_enabled_mask: u32,
}

impl DeviceDecInfo {
    pub fn validate_gaudi2(self) -> Result<Self> {
        if !GAUDI2_PCI_IDS.contains(&self.device_id) {
            return Err(Error::Topology);
        }
        if (self.decoder_enabled_mask & !DEC_FULL_MASK) != 0 {
            return Err(Error::Topology);
        }
        Ok(self)
    }
}

/// Outcome of `DRM_IOCTL_HL_WAIT_CS(HL_WAIT_CS_FLAGS_INTERRUPT)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WaitOutcome {
    pub status: u32,
    pub flags: u32,
    pub timestamp_nsec: i64,
}

/// Abstract VCMD MMIO + interrupt-wait transport for driver-mediated execution
/// and deterministic offline testing.
pub trait VcmdTransport {
    fn core(&self) -> DecCore;
    fn read_vcmd(&self, reg_offset: u16) -> Result<u32>;
    fn write_vcmd(&mut self, reg_offset: u16, value: u32) -> Result<()>;
    fn wait_interrupt(
        &mut self,
        user_target_va: u64,
        expected_target: u64,
        timeout_us: u64,
    ) -> Result<WaitOutcome>;
}

/// Execute the Tier B `hl-thunk-open/tests/common/tc.c` VCMD setup, reset,
/// launch, latched interrupt wait and fault classification over
/// any [`VcmdTransport`].
/// Use [run_counted_probe] for bridges which clear the interrupt on delivery.
///
/// **Fail-closed capability gate:** refuses any plan whose `capability` is not
/// [`CapabilityLevel::RegisterProbe`] before writing any VCMD register.
pub fn run_verified_plan<T: VcmdTransport>(
    transport: &mut T,
    plan: &VcmdPlan,
    status_dump_host: &mut [u8],
    timeout_us: u64,
    reset_poll_limit: u32,
) -> Result<CompletionReport> {
    run_probe(
        transport,
        plan,
        status_dump_host,
        timeout_us,
        reset_poll_limit,
        Probe::Irq,
    )
}

/// Run the two-buffer register probe on a VCMD 0x43421103 transport.
/// The bridge can clear normal and abnormal interrupts before readback.
/// Require the wait, matching dump and two identical terminal samples,
/// including the live command counts and independent AXI read/write totals.
/// The transport must own and retain both mappings until the VCMD stops,
/// also on an error or unwind. No codec or SOB commands are accepted.
pub fn run_counted_probe<T: VcmdTransport>(
    transport: &mut T,
    plan: &VcmdPlan,
    status_dump_host: &mut [u8],
    timeout_us: u64,
    reset_poll_limit: u32,
) -> Result<CompletionReport> {
    run_probe(
        transport,
        plan,
        status_dump_host,
        timeout_us,
        reset_poll_limit,
        Probe::Counts,
    )
}

// Tier A HL-225 VCMD SWREG0. An unqualified revision needs separate
// evidence for ordering of the terminal counts and bridge IRQ clear.
const COUNTED_VERSION: u32 = 0x4342_1103;

// A completed user-address wait only says SWREG26 has reached memory. On
// HL-225 a terminal JMP leaves VCMD pending with SWREG17 reading zero. For
// the two internally built register buffers only, prove the actual terminal
// state twice without relying on a latched IRQ or manufacturing one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Retirement {
    irq: u32,
    axi: u32,
    executed: u32,
    ready: u32,
    id: u32,
    ar: u32,
    rlast: u32,
    aw: u32,
    b: u32,
}

impl Retirement {
    fn read<T: VcmdTransport>(bus: &T) -> Result<Self> {
        Ok(Self {
            irq: bus.read_vcmd(vcmd::REG_IRQ_STATUS)?,
            axi: bus.read_vcmd(vcmd::REG_AXI_STATUS)?,
            executed: bus.read_vcmd(vcmd::REG_EXE_CMDBUF_COUNT)?,
            ready: bus.read_vcmd(vcmd::REG_RDY_CMDBUF_COUNT)?,
            id: bus.read_vcmd(vcmd::REG_CMDBUF_EXE_ID)?,
            ar: bus.read_vcmd(vcmd::REG_AXI_TOTAL_AR)?,
            rlast: bus.read_vcmd(vcmd::REG_AXI_TOTAL_R_LAST)?,
            aw: bus.read_vcmd(vcmd::REG_AXI_TOTAL_AW)?,
            b: bus.read_vcmd(vcmd::REG_AXI_TOTAL_B)?,
        })
    }

    fn complete(self) -> bool {
        matches!(self.irq, 0 | vcmd::IRQ_JMP)
            && WorkState::from_swreg15(self.axi) == WorkState::Pend
            && self.executed == 2
            && self.ready == 2
            && self.id == 1
            && self.ar == self.rlast
            && self.aw == self.b
    }
}

// A zero or inaccessible BAR can look idle. The version, trigger and both
// request/response pairs must be stable across the posted stop boundary.
#[cfg(any(test, all(target_os = "linux", target_arch = "x86_64")))]
fn stopped<T: VcmdTransport>(bus: &T) -> bool {
    let read = || -> Result<[u32; 7]> {
        Ok([
            bus.read_vcmd(vcmd::REG_HW_VERSION)?,
            bus.read_vcmd(vcmd::REG_CONTROL)?,
            bus.read_vcmd(vcmd::REG_AXI_STATUS)?,
            bus.read_vcmd(vcmd::REG_AXI_TOTAL_AR)?,
            bus.read_vcmd(vcmd::REG_AXI_TOTAL_R_LAST)?,
            bus.read_vcmd(vcmd::REG_AXI_TOTAL_AW)?,
            bus.read_vcmd(vcmd::REG_AXI_TOTAL_B)?,
        ])
    };
    let Ok(first) = read() else { return false };
    let [version, ctrl, axi, ar, last, aw, b] = first;
    version == COUNTED_VERSION
        && ctrl & vcmd::CTRL_START_TRIGGER == 0
        && WorkState::from_swreg15(axi).is_idle()
        && ar == last
        && aw == b
        && read().ok() == Some(first)
}

fn run_probe<T: VcmdTransport>(
    transport: &mut T,
    plan: &VcmdPlan,
    status_dump_host: &mut [u8],
    timeout_us: u64,
    reset_poll_limit: u32,
    probe: Probe,
) -> Result<CompletionReport> {
    let counted = probe != Probe::Irq;
    if plan.capability != CapabilityLevel::RegisterProbe {
        return Err(Error::CapabilityGate(plan.capability));
    }
    if plan.core != transport.core() {
        return Err(Error::Topology);
    }
    // The enum is descriptive, never an authorization token. Rebuild every
    // byte of the selected live command sequence. In particular an optional
    // RREG-to-SOB, a different DMA address or a forged codec plan cannot pass.
    let allowed = probe.plan(
        plan.core,
        DEC_FULL_MASK,
        plan.cb_dev_va,
        plan.status_dump_va,
    )?;
    if plan != &allowed
        || !plan.cb_dev_va.is_multiple_of(4096)
        || !plan.status_dump_va.is_multiple_of(4096)
        || status_dump_host.len() < VcmdPlan::TARGET_ID_OFFSET + 8
    {
        return Err(Error::BufferOwnership);
    }
    if counted
        && (reset_poll_limit < 2 || transport.read_vcmd(vcmd::REG_HW_VERSION)? != COUNTED_VERSION)
    {
        return Err(Error::Topology);
    }
    if !WorkState::from_swreg15(transport.read_vcmd(vcmd::REG_AXI_STATUS)?).is_idle()
        || transport.read_vcmd(vcmd::REG_CONTROL)? & vcmd::CTRL_START_TRIGGER != 0
    {
        return Err(Error::Completion);
    }
    if reset_poll_limit == 0 || timeout_us == 0 {
        return Err(Error::Completion);
    }

    probe.prepare(status_dump_host)?;
    // Pre-poison status dump so stale host memory can never satisfy completion.
    for chunk in status_dump_host[..VcmdPlan::MIN_STATUS_DUMP_BYTES as usize].chunks_exact_mut(4) {
        chunk.copy_from_slice(&STATUS_POISON_U32.to_le_bytes());
    }

    // command_submission.c _hl_interrupt_wait_ioctl_user_addr compares a
    // little-endian u64 with >=. SWREG26 is just 32 bits, and is the LAST
    // word written by this RREG. Leave the following padding word zero too.
    let at = VcmdPlan::TARGET_ID_OFFSET;
    status_dump_host[at..at + 8].fill(0);
    let target_host_ptr = status_dump_host.as_mut_ptr().wrapping_add(at) as u64;

    // 1. Basic VCMD setup (`hltests_basic_transformer_setup`).
    transport.write_vcmd(vcmd::REG_IRQ_STATUS, vcmd::IRQ_VALID_MASK)?;
    transport.write_vcmd(vcmd::REG_IRQ_CONTROL, vcmd::IRQ_VALID_MASK)?;
    transport.write_vcmd(
        vcmd::REG_TIMEOUT_CONTROL,
        (DEFAULT_TIMEOUT_CYCLES & vcmd::TIMEOUT_CYCLES_MASK) | vcmd::TIMEOUT_ENABLE_BIT,
    )?;
    transport.write_vcmd(vcmd::REG_EXT_INTR_GATE, 0xFFFF_FFFF)?;

    // 2. Bounded core reset (`hltests_reset_tc`).
    transport.write_vcmd(vcmd::REG_CONTROL, vcmd::CTRL_RESET_CORE)?;
    let mut reset_done = false;
    for _ in 0..reset_poll_limit {
        let ctrl = transport.read_vcmd(vcmd::REG_CONTROL)?;
        if (ctrl & vcmd::CTRL_RESET_CORE) == 0 {
            reset_done = true;
            break;
        }
    }
    if !reset_done {
        let _ = transport.write_vcmd(vcmd::REG_CONTROL, 0);
        return Err(Error::Fault(vcmd::IRQ_TIMEOUT));
    }

    // Re-clear reset IRQ bit after core reset.
    transport.write_vcmd(vcmd::REG_IRQ_STATUS, vcmd::IRQ_RESET)?;

    if transport.read_vcmd(vcmd::REG_IRQ_STATUS)? & vcmd::IRQ_VALID_MASK != 0 {
        return Err(Error::Completion);
    }

    // 3. Program first CB & trigger (`hltests_start_tc`).
    transport.write_vcmd(vcmd::REG_CMDBUF_ADDR_LSB, plan.cb_dev_va as u32)?;
    transport.write_vcmd(vcmd::REG_CMDBUF_ADDR_MSB, (plan.cb_dev_va >> 32) as u32)?;
    transport.write_vcmd(vcmd::REG_CMDBUF_LENGTH, plan.first_cb_bytes / 8)?;
    transport.write_vcmd(vcmd::REG_CMDBUF_EXE_ID, 0)?;
    transport.write_vcmd(vcmd::REG_RDY_CMDBUF_COUNT, plan.rdy_cmdbuf_count)?;
    transport.write_vcmd(vcmd::REG_EXE_CMDBUF_COUNT, 0)?;
    if counted
        && (transport.read_vcmd(vcmd::REG_EXE_CMDBUF_COUNT)? != 0
            || transport.read_vcmd(vcmd::REG_RDY_CMDBUF_COUNT)? != 2
            || transport.read_vcmd(vcmd::REG_CMDBUF_EXE_ID)? != 0)
    {
        return Err(Error::Completion);
    }
    // Publish both host buffers before START, including non-temporal writes.
    #[cfg(target_arch = "x86_64")]
    // SAFETY: SSE2 is in the x86-64 baseline.
    unsafe {
        core::arch::x86_64::_mm_sfence()
    };
    std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
    transport.write_vcmd(vcmd::REG_CONTROL, vcmd::CTRL_START_TRIGGER)?;

    // The kernel can observe RREG before the terminal JMP. Require the JMP
    // and a drained engine independently. The Linux transport also guards
    // cleanup on every error and unwind, before any pinned buffer can drop.
    let result = (|| {
        let wait = transport.wait_interrupt(
            target_host_ptr,
            u64::from(plan.expected_cb_id),
            timeout_us,
        )?;
        if counted {
            let mut last = None;
            for _ in 0..reset_poll_limit {
                let end = Retirement::read(transport)?;
                if wait.status != HL_WAIT_CS_STATUS_COMPLETED
                    || !matches!(end.irq, 0 | vcmd::IRQ_JMP)
                {
                    eprintln!("DEC wait {wait:x?} terminal {end:x?}");
                    return Ok((wait, end.axi, end.irq));
                }
                if end.complete() && Some(end) == last {
                    return Ok((wait, end.axi, end.irq));
                }
                last = Some(end);
                std::hint::spin_loop();
            }
            eprintln!("DEC wait {wait:x?} incomplete terminal {last:x?}");
            return Err(Error::Completion);
        }
        for _ in 0..reset_poll_limit {
            let irq = transport.read_vcmd(vcmd::REG_IRQ_STATUS)?;
            let axi = transport.read_vcmd(vcmd::REG_AXI_STATUS)?;
            if irq & vcmd::IRQ_ABNORMAL_MASK != 0
                || wait.status != HL_WAIT_CS_STATUS_COMPLETED
                || irq & vcmd::IRQ_JMP != 0 && WorkState::from_swreg15(axi).is_idle()
            {
                return Ok((wait, axi, irq));
            }
            std::hint::spin_loop();
        }
        Err(Error::Completion)
    })();
    transport.write_vcmd(vcmd::REG_CONTROL, 0)?;
    let (wait, swreg15, swreg17) = result?;
    std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
    if wait.status != HL_WAIT_CS_STATUS_COMPLETED {
        let cls = IrqClassification::classify(swreg17, swreg15, 0, 0);
        if !cls.is_clean() {
            return Err(Error::Fault(cls.severity));
        }
        return Err(Error::Completion);
    }

    if status_dump_host[at..at + 8] != u64::from(plan.expected_cb_id).to_le_bytes()
        || g2cf_proto::read_u32_le(status_dump_host, vcmd::REG_RDY_CMDBUF_COUNT as usize)
            != plan.rdy_cmdbuf_count
        || g2cf_proto::read_u32_le(status_dump_host, vcmd::REG_EXE_CMDBUF_COUNT as usize) != 1
        || g2cf_proto::read_u32_le(status_dump_host, 0)
            != transport.read_vcmd(vcmd::REG_HW_VERSION)?
        || !(swreg17 == vcmd::IRQ_JMP || (counted && swreg17 == 0))
    {
        let cls = IrqClassification::classify(swreg17, swreg15, 0, 0);
        return Err(if cls.is_clean() {
            Error::Completion
        } else {
            Error::Fault(cls.severity)
        });
    }
    if counted {
        plan.completion_report(status_dump_host, None, swreg15, swreg17, 0)
    } else {
        plan.verify_completion(status_dump_host, None, swreg15, swreg17, 0)
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
pub mod linux {
    use super::*;
    use g2cf_proto::dec::BLOCK_SIZE;
    use std::ffi::{CString, c_int, c_ulong, c_void};
    use std::ptr;

    const O_RDWR: c_int = 2;
    const O_CLOEXEC: c_int = 0o200_0000;
    const PROT_READ: c_int = 1;
    const PROT_WRITE: c_int = 2;
    const MAP_SHARED: c_int = 1;
    const MAP_FAILED: *mut c_void = !0usize as *mut c_void;

    unsafe extern "C" {
        fn open(path: *const i8, oflag: c_int, ...) -> c_int;
        fn close(fd: c_int) -> c_int;
        fn ioctl(fd: c_int, request: c_ulong, ...) -> c_int;
        fn mmap(
            addr: *mut c_void,
            length: usize,
            prot: c_int,
            flags: c_int,
            fd: c_int,
            offset: i64,
        ) -> *mut c_void;
        fn munmap(addr: *mut c_void, length: usize) -> c_int;
        fn posix_memalign(memptr: *mut *mut c_void, alignment: usize, size: usize) -> c_int;
        fn free(ptr: *mut c_void);
        fn __errno_location() -> *mut c_int;
    }

    fn last_errno() -> i32 {
        // SAFETY: `__errno_location` returns a valid thread-local errno pointer on Linux glibc.
        unsafe { *__errno_location() }
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct HlInfoArgs {
        return_pointer: u64,
        return_size: u32,
        op: u32,
        arg0: u32,
        arg1: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct HlMemArgs {
        arg0: u64,
        arg1: u64,
        arg2: u64,
        op: u32,
        flags: u32,
        ctx_id: u32,
        num_of_elements: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct HlWaitCsArgs {
        w0: u64,
        w1: u64,
        ctx_id: u32,
        flags: u32,
        interrupt_timeout_us: u64,
        cq_counters_offset: u64,
        timestamp_handle: u64,
        timestamp_offset: u64,
    }

    const _: () = {
        assert!(std::mem::size_of::<HlInfoArgs>() == 24);
        assert!(std::mem::size_of::<HlMemArgs>() == 40);
        assert!(std::mem::size_of::<HlWaitCsArgs>() == 56);
    };

    /// RAII pinned host DMA buffer mapped into the device PMMU via `HL_MEM_OP_MAP`.
    struct PinnedHostBuffer {
        fd: c_int,
        host_ptr: *mut u8,
        len: usize,
        dev_va: u64,
    }

    impl PinnedHostBuffer {
        fn alloc_and_map(fd: c_int) -> Result<Self> {
            let aligned_len: usize = 4096;
            let mut raw: *mut c_void = ptr::null_mut();
            // SAFETY: `posix_memalign` initializes `raw` to a 4096B-aligned heap block.
            let rc = unsafe { posix_memalign(&mut raw, 4096, aligned_len) };
            if rc != 0 || raw.is_null() {
                return Err(Error::Driver(rc));
            }
            // SAFETY: `raw` points to `aligned_len` writable bytes.
            unsafe { ptr::write_bytes(raw.cast::<u8>(), 0, aligned_len) };

            let mut args = HlMemArgs {
                arg0: raw as u64,
                arg1: 0,
                arg2: aligned_len as u64,
                op: HL_MEM_OP_MAP,
                flags: HL_MEM_USERPTR,
                ctx_id: 0,
                num_of_elements: 0,
            };
            // SAFETY: `DRM_IOCTL_HL_MEMORY` expects `HlMemArgs` (40 bytes).
            let irc = unsafe { ioctl(fd, DRM_IOCTL_HL_MEMORY as c_ulong, &mut args) };
            if irc != 0 || args.arg0 == 0 {
                let e = last_errno();
                // SAFETY: `raw` was allocated by `posix_memalign`.
                unsafe { free(raw) };
                return Err(Error::Driver(if e != 0 { e } else { -1 }));
            }

            Ok(Self {
                fd,
                host_ptr: raw.cast::<u8>(),
                len: aligned_len,
                dev_va: args.arg0,
            })
        }

        #[must_use]
        pub const fn dev_va(&self) -> u64 {
            self.dev_va
        }

        #[must_use]
        pub fn as_slice(&self) -> &[u8] {
            // SAFETY: `host_ptr` is valid for `len` bytes for the lifetime of `self`.
            unsafe { std::slice::from_raw_parts(self.host_ptr, self.len) }
        }

        pub fn as_mut_slice(&mut self) -> &mut [u8] {
            // SAFETY: `&mut self` grants exclusive access to `host_ptr[..len]`.
            unsafe { std::slice::from_raw_parts_mut(self.host_ptr, self.len) }
        }
    }

    impl Drop for PinnedHostBuffer {
        fn drop(&mut self) {
            let mut args = HlMemArgs {
                arg0: self.dev_va,
                arg1: 0,
                arg2: 0,
                op: HL_MEM_OP_UNMAP,
                flags: 0,
                ctx_id: 0,
                num_of_elements: 0,
            };
            // SAFETY: unmaps the previously mapped `dev_va` before freeing host memory.
            unsafe {
                // Never return still-mapped pages to the allocator.
                if ioctl(self.fd, DRM_IOCTL_HL_MEMORY as c_ulong, &mut args) == 0 {
                    free(self.host_ptr.cast::<c_void>());
                } else {
                    eprintln!("DEC unmap failed, retaining host allocation");
                }
            }
        }
    }

    /// Live Linux `habanalabs` device handle for opt-in DEC VCMD execution.
    pub struct LinuxHabanalabsDriver {
        fd: c_int,
        info: DeviceDecInfo,
    }

    impl LinuxHabanalabsDriver {
        /// Open `/dev/accel/accelN` and verify Gaudi 2 + `decoder_enabled_mask`.
        pub fn open(path: &str) -> Result<Self> {
            crate::runtime::lease().map_err(|_| Error::Lease)?;
            let cpath = CString::new(path).map_err(|_| Error::Driver(22))?;
            // SAFETY: `cpath` is NUL-terminated.
            let fd = unsafe { open(cpath.as_ptr(), O_RDWR | O_CLOEXEC) };
            if fd < 0 {
                return Err(Error::Driver(last_errno()));
            }
            let mut ip_buf = [0u8; 304];
            let mut args = HlInfoArgs {
                return_pointer: ip_buf.as_mut_ptr() as u64,
                return_size: ip_buf.len() as u32,
                op: HL_INFO_HW_IP_INFO,
                arg0: 0,
                arg1: 0,
            };
            // SAFETY: `DRM_IOCTL_HL_INFO` writes at most `return_size` bytes into `ip_buf`.
            let rc = unsafe { ioctl(fd, DRM_IOCTL_HL_INFO as c_ulong, &mut args) };
            if rc != 0 {
                let e = last_errno();
                unsafe { close(fd) };
                return Err(Error::Driver(e));
            }
            let device_id = g2cf_proto::read_u32_le(&ip_buf, 32);
            let decoder_enabled_mask = g2cf_proto::read_u32_le(&ip_buf, 40);
            let info = match (DeviceDecInfo {
                device_id,
                decoder_enabled_mask,
            })
            .validate_gaudi2()
            {
                Ok(v) => v,
                Err(e) => {
                    unsafe { close(fd) };
                    return Err(e);
                }
            };
            Ok(Self { fd, info })
        }

        #[must_use]
        pub const fn info(&self) -> DeviceDecInfo {
            self.info
        }

        /// Read the controller status using an owned two-buffer probe.
        pub fn probe(&mut self, core: DecCore) -> Result<CompletionReport> {
            Ok(self.read_registers(core, Probe::Counts)?.0)
        }

        /// Read the controller and the fixed decoder ID, configuration and synthesis
        /// words. Does not program, start or ungate the codec or its postprocessor.
        pub fn synthesis(&mut self, core: DecCore) -> Result<(CompletionReport, Synthesis)> {
            let (report, synth) = self.read_registers(core, Probe::Synthesis)?;
            Ok((report, synth.ok_or(Error::Completion)?))
        }

        /// Allocate both pages inside this scope.
        /// No caller-controlled command bytes, device addresses, synchronization
        /// objects or block handles may enter the Linux transport.
        fn read_registers(
            &mut self,
            core: DecCore,
            probe: Probe,
        ) -> Result<(CompletionReport, Option<Synthesis>)> {
            crate::runtime::lease().map_err(|_| Error::Lease)?;
            if !core
                .is_enabled_in(self.info.decoder_enabled_mask)
                .map_err(|_| Error::Topology)?
            {
                return Err(Error::Topology);
            }
            let mut cb = PinnedHostBuffer::alloc_and_map(self.fd)?;
            let mut status = PinnedHostBuffer::alloc_and_map(self.fd)?;
            let plan = probe.plan(
                core,
                self.info.decoder_enabled_mask,
                cb.dev_va(),
                status.dev_va(),
            )?;
            cb.as_mut_slice().fill(crate::dec::GUARD_BYTE);
            cb.as_mut_slice()[..plan.cb_bytes.len()].copy_from_slice(&plan.cb_bytes);
            status.as_mut_slice().fill(crate::dec::GUARD_BYTE);
            let (result, before, after) = {
                // The arm guard is destroyed first, also on an unwind.
                let mut mapped = self.map_core(core)?;
                let before = mapped.status();
                let result = run_probe(
                    &mut mapped,
                    &plan,
                    status.as_mut_slice(),
                    5_000_000,
                    1024,
                    probe,
                );
                (result, before, mapped.status())
            };
            if result.is_err() {
                let dump = [
                    vcmd::REG_HW_VERSION,
                    vcmd::REG_EXE_CMDBUF_COUNT,
                    vcmd::REG_RDY_CMDBUF_COUNT,
                    vcmd::REG_CMDBUF_EXE_ID,
                ]
                .map(|offset| g2cf_proto::read_u32_le(status.as_slice(), offset as usize));
                eprintln!(
                    "DEC {} status [version, control, AXI, IRQ, executed, ready, id] before {before:x?} after {after:x?}, dump [version, executed, ready, id] {dump:x?}",
                    core.id()
                );
            }
            if cb.as_slice()[..plan.cb_bytes.len()] != plan.cb_bytes
                || cb.as_slice()[plan.cb_bytes.len()..]
                    .iter()
                    .any(|&v| v != crate::dec::GUARD_BYTE)
            {
                return Err(Error::GuardCorrupted);
            }
            Ok((result?, probe.check(status.as_slice())?))
        }

        /// Map one enabled DEC core's 4 KiB VCMD register block via `HL_MEM_OP_MAP_BLOCK`.
        fn map_core(&self, core: DecCore) -> Result<MappedVcmdCore> {
            if !core
                .is_enabled_in(self.info.decoder_enabled_mask)
                .map_err(|_| Error::Topology)?
            {
                return Err(Error::Topology);
            }
            let mut args = HlMemArgs {
                arg0: core.cmd_block_addr(),
                arg1: 0,
                arg2: 0,
                op: HL_MEM_OP_MAP_BLOCK,
                flags: 0,
                ctx_id: 0,
                num_of_elements: 0,
            };
            // SAFETY: `HL_MEM_OP_MAP_BLOCK` returns `(block_handle, block_size)` in `arg0/arg1`.
            let rc = unsafe { ioctl(self.fd, DRM_IOCTL_HL_MEMORY as c_ulong, &mut args) };
            if rc != 0 {
                return Err(Error::Driver(last_errno()));
            }
            let block_handle = args.arg0;
            let block_size = (args.arg1 & 0xFFFF_FFFF) as u32;
            if block_size != BLOCK_SIZE {
                return Err(Error::Topology);
            }
            // SAFETY: maps the driver-granted 4 KiB VCMD MMIO aperture for `core`.
            let ptr = unsafe {
                mmap(
                    ptr::null_mut(),
                    block_size as usize,
                    PROT_READ | PROT_WRITE,
                    MAP_SHARED,
                    self.fd,
                    block_handle as i64,
                )
            };
            if ptr == MAP_FAILED || ptr.is_null() {
                return Err(Error::Driver(last_errno()));
            }
            Ok(MappedVcmdCore {
                fd: self.fd,
                core,
                mmio: ptr.cast::<u32>(),
                bytes: block_size as usize,
                armed: false,
            })
        }
    }

    impl Drop for LinuxHabanalabsDriver {
        fn drop(&mut self) {
            unsafe {
                let _ = close(self.fd);
            }
        }
    }

    /// RAII 4 KiB `mmap` of one Gaudi 2 DEC core's user-accessible `VSI_CMD` block.
    struct MappedVcmdCore {
        armed: bool,
        fd: c_int,
        core: DecCore,
        mmio: *mut u32,
        bytes: usize,
    }

    impl VcmdTransport for MappedVcmdCore {
        fn core(&self) -> DecCore {
            self.core
        }

        fn read_vcmd(&self, reg_offset: u16) -> Result<u32> {
            if !reg_offset.is_multiple_of(4) || usize::from(reg_offset) + 4 > self.bytes {
                return Err(Error::CommandBuffer(vcmd::CbError::RegAperture));
            }
            // SAFETY: `reg_offset` is 4-byte aligned and inside the 4 KiB VCMD mapping.
            Ok(unsafe { ptr::read_volatile(self.mmio.add(usize::from(reg_offset / 4))) })
        }

        fn write_vcmd(&mut self, reg_offset: u16, value: u32) -> Result<()> {
            if !reg_offset.is_multiple_of(4) || usize::from(reg_offset) + 4 > self.bytes {
                return Err(Error::CommandBuffer(vcmd::CbError::RegAperture));
            }
            if vcmd::reg_is_readonly(reg_offset) {
                return Err(Error::CommandBuffer(vcmd::CbError::ReadOnlyReg));
            }
            if reg_offset == vcmd::REG_CONTROL && value & vcmd::CTRL_START_TRIGGER != 0 {
                self.armed = true;
            }
            // SAFETY: `reg_offset` is 4-byte aligned, writable, and inside the 4 KiB mapping.
            unsafe { ptr::write_volatile(self.mmio.add(usize::from(reg_offset / 4)), value) };
            Ok(())
        }

        fn wait_interrupt(
            &mut self,
            user_target_va: u64,
            expected_target: u64,
            timeout_us: u64,
        ) -> Result<WaitOutcome> {
            let flags = HL_WAIT_CS_FLAGS_INTERRUPT | (self.core.user_irq_id() << 20);
            let mut args = HlWaitCsArgs {
                w0: user_target_va,
                w1: expected_target,
                ctx_id: 0,
                flags,
                interrupt_timeout_us: timeout_us,
                cq_counters_offset: 0,
                timestamp_handle: 0,
                timestamp_offset: 0,
            };
            // SAFETY: `DRM_IOCTL_HL_WAIT_CS` expects `HlWaitCsArgs` (56 bytes).
            let rc = unsafe { ioctl(self.fd, DRM_IOCTL_HL_WAIT_CS as c_ulong, &mut args) };
            if rc != 0 {
                return Err(Error::Driver(last_errno()));
            }
            Ok(WaitOutcome {
                status: args.w0 as u32,
                flags: (args.w0 >> 32) as u32,
                timestamp_nsec: args.w1 as i64,
            })
        }
    }

    impl MappedVcmdCore {
        fn status(&self) -> [Result<u32>; 7] {
            [
                vcmd::REG_HW_VERSION,
                vcmd::REG_CONTROL,
                vcmd::REG_AXI_STATUS,
                vcmd::REG_IRQ_STATUS,
                vcmd::REG_EXE_CMDBUF_COUNT,
                vcmd::REG_RDY_CMDBUF_COUNT,
                vcmd::REG_CMDBUF_EXE_ID,
            ]
            .map(|reg| self.read_vcmd(reg))
        }
    }

    impl Drop for MappedVcmdCore {
        fn drop(&mut self) {
            if self.armed {
                // A timeout or interrupted wait does not retire a DMA. Stop,
                // drain the posted write and confirm idle twice, including
                // outstanding AXI bursts, before releasing either mapping.
                let _ = self.write_vcmd(vcmd::REG_CONTROL, 0);
                // Bound the fast poll. There is no safe unmap timeout or
                // permission to reset shared hardware. On a stuck core,
                // quarantine the owner and retain its pages and lease.
                let start = std::time::Instant::now();
                let mut reported = false;
                while !stopped(self) {
                    if start.elapsed() < std::time::Duration::from_millis(100) {
                        std::thread::sleep(std::time::Duration::from_millis(1));
                        continue;
                    }
                    if !reported {
                        use std::io::Write;
                        let _ = writeln!(
                            std::io::stderr(),
                            "DEC retirement unproved. Keeping the command and dump pages pinned"
                        );
                        reported = true;
                    }
                    std::thread::sleep(std::time::Duration::from_millis(250));
                }
            }
            // SAFETY: the block is inactive and mapped for exactly bytes.
            unsafe {
                let _ = munmap(self.mmio.cast::<c_void>(), self.bytes);
            }
        }
    }
}
