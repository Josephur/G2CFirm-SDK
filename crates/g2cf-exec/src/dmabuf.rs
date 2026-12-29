// SPDX-License-Identifier: MIT OR Apache-2.0
//! Linux x86-64 UAPI from drm/habanalabs_accel.h and drm/drm.h (Tier B).
//! HL exports mapped device memory. Import is on the peer DRM device.
//! A successful import alone does not prove peer DMA routing.
use std::{
    io,
    os::fd::{AsRawFd, BorrowedFd, FromRawFd, OwnedFd},
};
const HL_MEMORY: u64 = 0xc0286444;
const PRIME_FD_TO_HANDLE: u64 = 0xc00c642e;
const CLOEXEC: u32 = 0o2000000;
const HL_MEM_OP_ALLOC: u32 = 0;
const HL_MEM_OP_FREE: u32 = 1;
const HL_MEM_OP_MAP: u32 = 2;
const HL_MEM_OP_UNMAP: u32 = 3;
const HL_MEM_OP_EXPORT_DMABUF_FD: u32 = 5;
/// Out-of-tree HabanaLabs 1.24.2 reciprocal DMA-BUF import opcode
/// (Tier B `include/uapi/drm/habanalabs_accel.h:2493, 2609`, `common/memory.c:280, 2936`).
/// Maps a peer DMA-BUF FD into the importing device's Host PMMU VA range (`HL_VA_RANGE_TYPE_HOST`).
const HL_MEM_OP_REG_DMABUF_FD: u32 = 99;

#[derive(Default, Debug)]
#[repr(C)]
struct Memory {
    args: [u64; 3],
    op: u32,
    flags: u32,
    ctx: u32,
    elements: u32,
}
#[repr(C)]
struct Prime {
    handle: u32,
    flags: u32,
    fd: i32,
}

unsafe extern "C" {
    fn ioctl(fd: i32, request: u64, ...) -> i32;
}

impl Memory {
    fn call(mut self, dev: BorrowedFd<'_>) -> io::Result<u64> {
        // SAFETY: hl_mem_args is an in/out union. The largest member is
        // the initialized input. The output overlays its first word.
        if unsafe { ioctl(dev.as_raw_fd(), HL_MEMORY, &mut self) } < 0 {
            Err(crate::host::last_os_error())
        } else {
            Ok(self.args[0])
        }
    }
    fn export(base: u64, capacity: u64, offset: u64, bytes: u64) -> io::Result<Self> {
        if base == 0
            || bytes == 0
            || (base | bytes | offset) & 4095 != 0
            || base.checked_add(capacity).is_none()
            || offset > capacity
            || bytes > capacity - offset
        {
            return Err(io::ErrorKind::InvalidInput.into());
        }
        Ok(Self {
            args: [base, bytes, offset],
            op: HL_MEM_OP_EXPORT_DMABUF_FD,
            flags: CLOEXEC,
            ..Self::default()
        })
    }
    fn import_hl(dmabuf_fd: i32, bytes: u64) -> io::Result<Self> {
        if dmabuf_fd < 0 || bytes == 0 || (bytes & 4095) != 0 {
            return Err(io::ErrorKind::InvalidInput.into());
        }
        Ok(Self {
            args: [dmabuf_fd as u64, bytes, 0],
            op: HL_MEM_OP_REG_DMABUF_FD,
            flags: 0,
            ..Self::default()
        })
    }
}

/// Allocate and map a dedicated device HBM buffer directly on `dev` (`HL_MEM_OP_ALLOC` +
/// `HL_MEM_OP_MAP`), returning `(handle, device_virt_addr)` suitable for [`export`].
///
/// # Safety
/// `dev` must be an open habanalabs accelerator fd. The caller must release the mapping
/// via [`unmap_and_free_hbm`] after all exported DMA-BUF consumers have unmapped and closed it.
pub unsafe fn alloc_and_map_hbm(dev: BorrowedFd<'_>, bytes: u64) -> io::Result<(u64, u64)> {
    if bytes == 0 || (bytes & 4095) != 0 {
        return Err(io::ErrorKind::InvalidInput.into());
    }
    let handle = Memory {
        args: [bytes, 0, 0],
        op: HL_MEM_OP_ALLOC,
        ..Memory::default()
    }
    .call(dev)?;
    match (Memory {
        args: [0, handle, 0],
        op: HL_MEM_OP_MAP,
        ..Memory::default()
    })
    .call(dev)
    {
        Ok(va) if va != 0 => Ok((handle, va)),
        Ok(_) => {
            let _ = Memory {
                args: [handle, 0, 0],
                op: HL_MEM_OP_FREE,
                ..Memory::default()
            }
            .call(dev);
            Err(io::ErrorKind::InvalidData.into())
        }
        Err(e) => {
            let _ = Memory {
                args: [handle, 0, 0],
                op: HL_MEM_OP_FREE,
                ..Memory::default()
            }
            .call(dev);
            Err(e)
        }
    }
}

/// Unmap and free a device HBM allocation returned by [`alloc_and_map_hbm`].
///
/// # Safety
/// Every DMA-BUF exported from `va` must be unmapped by peers and closed before calling.
pub unsafe fn unmap_and_free_hbm(dev: BorrowedFd<'_>, handle: u64, va: u64) -> io::Result<()> {
    let r1 = Memory {
        args: [va, 0, 0],
        op: HL_MEM_OP_UNMAP,
        ..Memory::default()
    }
    .call(dev);
    let r2 = Memory {
        args: [handle, 0, 0],
        op: HL_MEM_OP_FREE,
        ..Memory::default()
    }
    .call(dev);
    r1.and(r2).map(|_| ())
}

/// Import a peer DMA-BUF FD into `dev`'s Host PMMU VA space via `HL_MEM_OP_REG_DMABUF_FD` (`op = 99`).
///
/// Returns the mapped `device_virt_addr` usable by PDMA (and TPC/MME) for zero-copy PCIe P2P DMA.
/// Release with [`unmap_hl`] before closing the DMA-BUF FD or freeing the exporter's HBM buffer.
///
/// # Safety
/// `dev` must be an open habanalabs fd supporting `HL_MEM_OP_REG_DMABUF_FD`, and `buf` must
/// be a valid DMA-BUF FD whose backing allocation stays alive until [`unmap_hl`] completes.
pub unsafe fn import_hl(
    dev: BorrowedFd<'_>,
    buf: BorrowedFd<'_>,
    bytes: u64,
) -> io::Result<u64> {
    let va = Memory::import_hl(buf.as_raw_fd(), bytes)?.call(dev)?;
    if va == 0 {
        return Err(io::ErrorKind::InvalidData.into());
    }
    Ok(va)
}

/// Unmap a device VA previously returned by [`import_hl`] (`HL_MEM_OP_UNMAP`).
///
/// # Safety
/// All in-flight DMA referencing `device_virt_addr` on `dev` must be drained first.
pub unsafe fn unmap_hl(dev: BorrowedFd<'_>, device_virt_addr: u64) -> io::Result<()> {
    if device_virt_addr == 0 {
        return Err(io::ErrorKind::InvalidInput.into());
    }
    Memory {
        args: [device_virt_addr, 0, 0],
        op: HL_MEM_OP_UNMAP,
        ..Memory::default()
    }
    .call(dev)
    .map(|_| ())
}
/// Export from the exact mapped VA returned by HL_MEM_OP_MAP. Keep the
/// backing allocation and mapping alive until all importers have drained.
///
/// # Safety
/// Pass a habanalabs device fd whose export ioctl returns a fresh owned fd.
/// The mapping must belong to that device and cover the stated capacity.
pub unsafe fn export(
    dev: BorrowedFd<'_>,
    base: u64,
    capacity: u64,
    offset: u64,
    bytes: u64,
) -> io::Result<OwnedFd> {
    let fd = Memory::export(base, capacity, offset, bytes)?.call(dev)? as i32;
    if fd < 0 {
        return Err(io::ErrorKind::InvalidData.into());
    }
    // SAFETY: successful HL_MEM_OP_EXPORT_DMABUF_FD returns a new fd.
    Ok(unsafe { OwnedFd::from_raw_fd(fd) })
}
/// Import on a DRM PRIME peer. The caller owns the per-file GEM namespace
/// and must GEM_CLOSE each unique handle exactly once, including aliases.
pub fn import_prime(peer: BorrowedFd<'_>, buf: BorrowedFd<'_>) -> io::Result<u32> {
    let mut p = Prime {
        handle: 0,
        flags: 0,
        fd: buf.as_raw_fd(),
    };
    // SAFETY: both descriptors remain borrowed and the kernel writes one drm_prime_handle.
    if unsafe { ioctl(peer.as_raw_fd(), PRIME_FD_TO_HANDLE, &mut p) } < 0 {
        return Err(crate::host::last_os_error());
    }
    if p.handle == 0 {
        return Err(io::ErrorKind::InvalidData.into());
    }
    Ok(p.handle)
}

/// Use an isolated temporary allocation. Never map it on the CPU, write
/// data, submit work or touch an existing user buffer.
pub(crate) fn probe(dev: BorrowedFd<'_>) -> io::Result<()> {
    let call = |op, args| {
        Memory {
            op,
            args,
            ..Memory::default()
        }
        .call(dev)
    };
    temporary_mapping(call, |base, size| {
        // SAFETY: the probe checks the driver and just mapped this allocation.
        unsafe { export(dev, base, size, 0, size) }.map(drop)
    })
}

fn temporary_mapping(
    mut call: impl FnMut(u32, [u64; 3]) -> io::Result<u64>,
    export_buffer: impl FnOnce(u64, u64) -> io::Result<()>,
) -> io::Result<()> {
    const SIZE: u64 = 32 << 20;
    let handle = call(0, [SIZE, 0, 0])?;
    let result = (|| {
        let base = call(2, [0, handle, 0])?;
        if base == 0 {
            return Err(io::ErrorKind::InvalidData.into());
        }
        let exported = export_buffer(base, SIZE);
        call(3, [base, 0, 0])?;
        exported
    })();
    call(1, [handle, 0, 0])?;
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        mem::{offset_of, size_of},
        os::fd::AsFd,
    };
    #[test]
    fn linux_layout() {
        assert_eq!(
            (
                size_of::<Memory>(),
                offset_of!(Memory, op),
                offset_of!(Memory, flags)
            ),
            (40, 24, 28)
        );
        assert_eq!((size_of::<Prime>(), offset_of!(Prime, fd)), (12, 8));
        let m = Memory::export(4096, 16384, 4096, 8192).unwrap();
        assert_eq!(m.args, [4096, 8192, 4096]);
        assert_eq!((m.op, m.flags, m.ctx, m.elements), (5, CLOEXEC, 0, 0));
        let imp = Memory::import_hl(7, 65536).unwrap();
        assert_eq!(imp.args, [7, 65536, 0]);
        assert_eq!((imp.op, imp.flags, imp.ctx, imp.elements), (99, 0, 0, 0));
        assert_eq!(
            Memory::import_hl(-1, 4096).unwrap_err().kind(),
            io::ErrorKind::InvalidInput
        );
        assert_eq!(
            Memory::import_hl(3, 0).unwrap_err().kind(),
            io::ErrorKind::InvalidInput
        );
        assert_eq!(
            Memory::import_hl(3, 4097).unwrap_err().kind(),
            io::ErrorKind::InvalidInput
        );
    }
    #[test]
    fn rejects_unaligned_wrapping_and_empty() {
        for (a, n, o, b) in [
            (1, 4096, 0, 4096),
            (0, 4096, 0, 4096),
            (4096, 4096, 0, 0),
            (4096, 4096, 4096, 4096),
            (4096, u64::MAX, 0, 4096),
            (4096, 4096, 1, 4096),
            (4096, 4096, 0, 1),
        ] {
            assert_eq!(
                Memory::export(a, n, o, b).unwrap_err().kind(),
                io::ErrorKind::InvalidInput
            );
        }
    }
    #[test]
    fn ioctl_errors_propagate() {
        let f = std::fs::File::open("/dev/null").unwrap();
        assert_eq!(
            Memory::export(4096, 4096, 0, 4096)
                .unwrap()
                .call(f.as_fd())
                .unwrap_err()
                .raw_os_error(),
            Some(25)
        );
        assert_eq!(
            import_prime(f.as_fd(), f.as_fd())
                .unwrap_err()
                .raw_os_error(),
            Some(25)
        );
        assert_eq!(probe(f.as_fd()).unwrap_err().raw_os_error(), Some(25));
    }

    #[test]
    fn cleanup_after_each_failure() {
        for failure in [0, 2, 5, 3, 1, 99] {
            let mut ops = Vec::new();
            let result = temporary_mapping(
                |op, args| {
                    ops.push(op);
                    match op {
                        0 => assert_eq!(args, [32 << 20, 0, 0]),
                        2 => assert_eq!(args, [0, 7, 0]),
                        3 => assert_eq!(args, [4096, 0, 0]),
                        1 => assert_eq!(args, [7, 0, 0]),
                        _ => unreachable!(),
                    }
                    if failure == op {
                        Err(io::Error::other("ioctl"))
                    } else {
                        Ok(if op == 0 { 7 } else { 4096 })
                    }
                },
                |base, size| {
                    assert_eq!((base, size), (4096, 32 << 20));
                    if failure == 5 {
                        Err(io::Error::other("export"))
                    } else {
                        Ok(())
                    }
                },
            );
            assert_eq!(result.is_ok(), failure == 99);
            match failure {
                0 => assert_eq!(ops, [0]),
                2 => assert_eq!(ops, [0, 2, 1]),
                _ => assert_eq!(ops, [0, 2, 3, 1]),
            }
        }
    }
}
