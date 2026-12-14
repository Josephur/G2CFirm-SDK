//! Zero-allocation `#![no_std]` Flattened Device Tree (DTB / FIT) parser.
//!
//! Reads the ARM64 boot DTB passed in `x0` by QEMU/U-Boot/Preboot and also inspects
//! FIT container (`0xD00DFEED`) properties without requiring heap allocation.

use core::mem::size_of;
use core::str;

use crate::ProtoError;

pub const FDT_MAGIC: u32 = 0xD00D_FEED;
pub const FDT_HEADER_SIZE: usize = 40;
pub const MAX_FDT_BYTES: usize = 16 * 1024 * 1024;

const FDT_BEGIN_NODE: u32 = 1;
const FDT_END_NODE: u32 = 2;
const FDT_PROP: u32 = 3;
const FDT_NOP: u32 = 4;
const FDT_END: u32 = 9;

/// Big-endian Flattened Device Tree header (40 bytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FdtHeader {
    pub magic: u32,
    pub totalsize: u32,
    pub off_dt_struct: u32,
    pub off_dt_strings: u32,
    pub off_mem_rsvmap: u32,
    pub version: u32,
    pub last_comp_version: u32,
    pub boot_cpuid_phys: u32,
    pub size_dt_strings: u32,
    pub size_dt_struct: u32,
}

/// Summary extracted by walking a DTB / FIT structure block once with zero heap allocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FdtSummary<'a> {
    pub header: FdtHeader,
    pub node_count: u32,
    pub prop_count: u32,
    pub address_cells: u32,
    pub size_cells: u32,
    pub model: Option<&'a str>,
    pub compatible: Option<&'a str>,
    pub mem_base: u64,
    pub mem_size: u64,
    pub cpu_count: u32,
    pub first_cpu_compat: Option<&'a str>,
    pub bootargs: Option<&'a str>,
    pub stdout_path: Option<&'a str>,
    pub rng_seed_len: usize,
    pub psci_method: Option<&'a str>,
    pub intc_compat: Option<&'a str>,
    pub intc_reg0_base: u64,
    pub intc_reg0_size: u64,
    pub intc_reg1_base: u64,
    pub intc_reg1_size: u64,
    pub uart_compat: Option<&'a str>,
    pub uart_base: u64,
    pub uart_size: u64,
    pub fit_image_count: u32,
}

#[derive(Debug, Clone, Copy)]
pub struct FdtView<'a> {
    bytes: &'a [u8],
    header: FdtHeader,
}

#[inline]
fn read_u32_be(bytes: &[u8], off: usize) -> Option<u32> {
    let slice = bytes.get(off..off + 4)?;
    Some(u32::from_be_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

#[inline]
fn read_u64_be(bytes: &[u8], off: usize) -> Option<u64> {
    let hi = read_u32_be(bytes, off)? as u64;
    let lo = read_u32_be(bytes, off + 4)? as u64;
    Some((hi << 32) | lo)
}

#[inline]
fn align4(v: usize) -> Option<usize> {
    v.checked_add(3).map(|n| n & !3)
}

fn cstr_prefix(bytes: &[u8]) -> Option<&str> {
    let nul = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    str::from_utf8(&bytes[..nul]).ok()
}

fn read_cells(bytes: &[u8], off: usize, cells: u32) -> Option<u64> {
    match cells {
        1 => read_u32_be(bytes, off).map(u64::from),
        2 => read_u64_be(bytes, off),
        _ => None,
    }
}

fn starts_with_prefix(name: &str, prefix: &str) -> bool {
    name == prefix
        || (name.starts_with(prefix) && matches!(name.as_bytes().get(prefix.len()), Some(b'@')))
}

impl FdtHeader {
    pub fn parse(bytes: &[u8]) -> Result<Self, ProtoError> {
        if bytes.len() < FDT_HEADER_SIZE {
            return Err(ProtoError::BufferTooSmall {
                expected: FDT_HEADER_SIZE,
                actual: bytes.len(),
            });
        }
        let magic = read_u32_be(bytes, 0).unwrap_or(0);
        if magic != FDT_MAGIC {
            return Err(ProtoError::InvalidMagic {
                expected: FDT_MAGIC,
                actual: magic,
            });
        }
        let hdr = Self {
            magic,
            totalsize: read_u32_be(bytes, 4).unwrap_or(0),
            off_dt_struct: read_u32_be(bytes, 8).unwrap_or(0),
            off_dt_strings: read_u32_be(bytes, 12).unwrap_or(0),
            off_mem_rsvmap: read_u32_be(bytes, 16).unwrap_or(0),
            version: read_u32_be(bytes, 20).unwrap_or(0),
            last_comp_version: read_u32_be(bytes, 24).unwrap_or(0),
            boot_cpuid_phys: read_u32_be(bytes, 28).unwrap_or(0),
            size_dt_strings: read_u32_be(bytes, 32).unwrap_or(0),
            size_dt_struct: read_u32_be(bytes, 36).unwrap_or(0),
        };
        if hdr.version < 16 {
            return Err(ProtoError::UnsupportedVersion {
                expected: 17,
                actual: hdr.version,
            });
        }
        let total = hdr.totalsize as usize;
        if total < FDT_HEADER_SIZE || total > bytes.len() {
            return Err(ProtoError::InvalidSize {
                expected: total,
                actual: bytes.len(),
            });
        }
        let struct_end = (hdr.off_dt_struct as usize)
            .checked_add(hdr.size_dt_struct as usize)
            .ok_or(ProtoError::OutOfRange)?;
        let str_end = (hdr.off_dt_strings as usize)
            .checked_add(hdr.size_dt_strings as usize)
            .ok_or(ProtoError::OutOfRange)?;
        if struct_end > total || str_end > total || (hdr.off_dt_struct as usize) < FDT_HEADER_SIZE {
            return Err(ProtoError::OutOfRange);
        }
        Ok(hdr)
    }
}

impl<'a> FdtView<'a> {
    /// Parse a validated FDT byte slice.
    pub fn parse(bytes: &'a [u8]) -> Result<Self, ProtoError> {
        let header = FdtHeader::parse(bytes)?;
        Ok(Self {
            bytes: &bytes[..header.totalsize as usize],
            header,
        })
    }

    /// Construct an `FdtView` from a bootloader/QEMU physical DTB pointer.
    ///
    /// # Safety
    /// `ptr` must either be null (returns `Err`) or point to readable, aligned memory
    /// containing a valid DTB of size `totalsize <= MAX_FDT_BYTES`.
    pub unsafe fn from_raw_ptr(ptr: *const u8) -> Result<FdtView<'static>, ProtoError> {
        if ptr.is_null() {
            return Err(ProtoError::OutOfRange);
        }
        // SAFETY: caller guarantees ptr is valid for at least FDT_HEADER_SIZE bytes.
        let hdr_bytes = unsafe { core::slice::from_raw_parts(ptr, FDT_HEADER_SIZE) };
        let magic = read_u32_be(hdr_bytes, 0).unwrap_or(0);
        if magic != FDT_MAGIC {
            return Err(ProtoError::InvalidMagic {
                expected: FDT_MAGIC,
                actual: magic,
            });
        }
        let totalsize = read_u32_be(hdr_bytes, 4).unwrap_or(0) as usize;
        if !(FDT_HEADER_SIZE..=MAX_FDT_BYTES).contains(&totalsize) {
            return Err(ProtoError::InvalidSize {
                expected: MAX_FDT_BYTES,
                actual: totalsize,
            });
        }
        // SAFETY: caller guarantees the DTB mapping remains valid for `totalsize` bytes.
        let full = unsafe { core::slice::from_raw_parts(ptr, totalsize) };
        FdtView::parse(full)
    }

    pub fn header(&self) -> FdtHeader {
        self.header
    }

    pub fn as_bytes(&self) -> &'a [u8] {
        self.bytes
    }

    fn prop_name(&self, nameoff: usize) -> Option<&'a str> {
        let s_off = (self.header.off_dt_strings as usize).checked_add(nameoff)?;
        let s_end = (self.header.off_dt_strings as usize) + (self.header.size_dt_strings as usize);
        if s_off >= s_end {
            return None;
        }
        cstr_prefix(&self.bytes[s_off..s_end])
    }

    /// Walk all properties in the FDT, invoking `f(node_path_segments, prop_name, value)`
    /// for each property with zero heap allocation.
    pub fn for_each_prop<F>(&self, mut f: F) -> Result<(), ProtoError>
    where
        F: FnMut(&[&'a str], &'a str, &'a [u8]),
    {
        let struct_start = self.header.off_dt_struct as usize;
        let struct_end = struct_start + (self.header.size_dt_struct as usize);
        let mut pos = struct_start;
        let mut stack: [&'a str; 16] = [""; 16];
        let mut depth: usize = 0;

        while pos + size_of::<u32>() <= struct_end {
            let token = read_u32_be(self.bytes, pos).ok_or(ProtoError::OutOfRange)?;
            pos += 4;
            match token {
                FDT_BEGIN_NODE => {
                    let name = cstr_prefix(&self.bytes[pos..struct_end])
                        .ok_or(ProtoError::OutOfRange)?;
                    let step = align4(name.len() + 1).ok_or(ProtoError::OutOfRange)?;
                    pos = pos.checked_add(step).ok_or(ProtoError::OutOfRange)?;
                    if pos > struct_end {
                        return Err(ProtoError::OutOfRange);
                    }
                    if depth < stack.len() {
                        stack[depth] = name;
                    }
                    depth += 1;
                }
                FDT_END_NODE => {
                    if depth == 0 {
                        return Err(ProtoError::OutOfRange);
                    }
                    depth -= 1;
                }
                FDT_PROP => {
                    let len = read_u32_be(self.bytes, pos).ok_or(ProtoError::OutOfRange)? as usize;
                    let nameoff =
                        read_u32_be(self.bytes, pos + 4).ok_or(ProtoError::OutOfRange)? as usize;
                    pos += 8;
                    let val_end = pos.checked_add(len).ok_or(ProtoError::OutOfRange)?;
                    if val_end > struct_end {
                        return Err(ProtoError::OutOfRange);
                    }
                    let val = &self.bytes[pos..val_end];
                    let step = align4(len).ok_or(ProtoError::OutOfRange)?;
                    pos = pos.checked_add(step).ok_or(ProtoError::OutOfRange)?;
                    if pos > struct_end {
                        return Err(ProtoError::OutOfRange);
                    }
                    if let Some(pname) = self.prop_name(nameoff) {
                        let visible = depth.min(stack.len());
                        f(&stack[..visible], pname, val);
                    }
                }
                FDT_NOP => {}
                FDT_END => break,
                _ => return Err(ProtoError::InvalidSize { expected: 1, actual: token as usize }),
            }
        }
        Ok(())
    }

    /// Walk all DTB nodes once without allocation and collect summary metadata.
    pub fn summarize(&self) -> Result<FdtSummary<'a>, ProtoError> {
        let mut s = FdtSummary {
            header: self.header,
            node_count: 0,
            prop_count: 0,
            address_cells: 2,
            size_cells: 2,
            model: None,
            compatible: None,
            mem_base: 0,
            mem_size: 0,
            cpu_count: 0,
            first_cpu_compat: None,
            bootargs: None,
            stdout_path: None,
            rng_seed_len: 0,
            psci_method: None,
            intc_compat: None,
            intc_reg0_base: 0,
            intc_reg0_size: 0,
            intc_reg1_base: 0,
            intc_reg1_size: 0,
            uart_compat: None,
            uart_base: 0,
            uart_size: 0,
            fit_image_count: 0,
        };

        let struct_start = self.header.off_dt_struct as usize;
        let struct_end = struct_start + (self.header.size_dt_struct as usize);
        let mut pos = struct_start;

        let mut stack: [&'a str; 16] = [""; 16];
        let mut depth: usize = 0;

        let mut cur_is_cpu = false;
        let mut cur_cpu_compat: Option<&'a str> = None;
        let mut cur_intc = false;
        let mut cur_uart = false;

        while pos + size_of::<u32>() <= struct_end {
            let token = read_u32_be(self.bytes, pos).ok_or(ProtoError::OutOfRange)?;
            pos += 4;
            match token {
                FDT_BEGIN_NODE => {
                    let name = cstr_prefix(&self.bytes[pos..struct_end])
                        .ok_or(ProtoError::OutOfRange)?;
                    let step = align4(name.len() + 1).ok_or(ProtoError::OutOfRange)?;
                    pos = pos.checked_add(step).ok_or(ProtoError::OutOfRange)?;
                    if pos > struct_end {
                        return Err(ProtoError::OutOfRange);
                    }
                    s.node_count = s.node_count.saturating_add(1);
                    if depth < stack.len() {
                        stack[depth] = name;
                    }
                    if depth == 2 && stack[1] == "images" {
                        s.fit_image_count = s.fit_image_count.saturating_add(1);
                    }
                    depth += 1;
                    cur_is_cpu = false;
                    cur_cpu_compat = None;
                    cur_intc = false;
                    cur_uart = starts_with_prefix(name, "pl011")
                        || starts_with_prefix(name, "serial");
                }
                FDT_END_NODE => {
                    if cur_is_cpu {
                        s.cpu_count = s.cpu_count.saturating_add(1);
                        if s.first_cpu_compat.is_none() {
                            s.first_cpu_compat = cur_cpu_compat;
                        }
                    }
                    cur_is_cpu = false;
                    cur_cpu_compat = None;
                    cur_intc = false;
                    cur_uart = false;
                    if depth == 0 {
                        return Err(ProtoError::OutOfRange);
                    }
                    depth -= 1;
                }
                FDT_PROP => {
                    let len = read_u32_be(self.bytes, pos).ok_or(ProtoError::OutOfRange)? as usize;
                    let nameoff =
                        read_u32_be(self.bytes, pos + 4).ok_or(ProtoError::OutOfRange)? as usize;
                    pos += 8;
                    let val_end = pos.checked_add(len).ok_or(ProtoError::OutOfRange)?;
                    if val_end > struct_end {
                        return Err(ProtoError::OutOfRange);
                    }
                    let val = &self.bytes[pos..val_end];
                    let step = align4(len).ok_or(ProtoError::OutOfRange)?;
                    pos = pos.checked_add(step).ok_or(ProtoError::OutOfRange)?;
                    if pos > struct_end {
                        return Err(ProtoError::OutOfRange);
                    }
                    s.prop_count = s.prop_count.saturating_add(1);

                    let Some(pname) = self.prop_name(nameoff) else {
                        continue;
                    };
                    let cur_node = if depth > 0 && depth - 1 < stack.len() {
                        stack[depth - 1]
                    } else {
                        ""
                    };
                    let parent_node = if depth > 1 && depth - 2 < stack.len() {
                        stack[depth - 2]
                    } else {
                        ""
                    };

                    if depth == 1 {
                        match pname {
                            "#address-cells" if val.len() >= 4 => {
                                s.address_cells = read_u32_be(val, 0).unwrap_or(2);
                            }
                            "#size-cells" if val.len() >= 4 => {
                                s.size_cells = read_u32_be(val, 0).unwrap_or(2);
                            }
                            "model" => s.model = cstr_prefix(val),
                            "compatible" => s.compatible = cstr_prefix(val),
                            _ => {}
                        }
                    } else if depth == 2 && cur_node == "chosen" {
                        match pname {
                            "bootargs" => s.bootargs = cstr_prefix(val),
                            "stdout-path" => s.stdout_path = cstr_prefix(val),
                            "rng-seed" => s.rng_seed_len = val.len(),
                            _ => {}
                        }
                    } else if depth == 2 && starts_with_prefix(cur_node, "memory") && pname == "reg" {
                        let ac = s.address_cells;
                        let sc = s.size_cells;
                        let ac_bytes = (ac as usize) * 4;
                        if let (0, Some(base), Some(size)) = (
                            s.mem_size,
                            read_cells(val, 0, ac),
                            read_cells(val, ac_bytes, sc),
                        ) {
                            s.mem_base = base;
                            s.mem_size = size;
                        }
                    } else if depth == 2 && cur_node == "psci" && pname == "method" {
                        s.psci_method = cstr_prefix(val);
                    } else if depth == 3 && parent_node == "cpus" {
                        match pname {
                            "device_type" if cstr_prefix(val) == Some("cpu") => {
                                cur_is_cpu = true;
                            }
                            "compatible" => {
                                cur_cpu_compat = cstr_prefix(val);
                            }
                            _ => {}
                        }
                    } else if (depth == 2 || (depth == 3 && parent_node == "soc"))
                        && (starts_with_prefix(cur_node, "intc")
                            || starts_with_prefix(cur_node, "interrupt-controller"))
                    {
                        match pname {
                            "interrupt-controller" => cur_intc = true,
                            "compatible" if s.intc_compat.is_none() => {
                                s.intc_compat = cstr_prefix(val);
                                cur_intc = true;
                            }
                            "reg"
                                if s.intc_reg0_size == 0
                                    && (cur_intc
                                        || starts_with_prefix(cur_node, "intc")
                                        || starts_with_prefix(cur_node, "interrupt-controller")) =>
                            {
                                let ac = s.address_cells;
                                let sc = s.size_cells;
                                let stride = ((ac + sc) as usize) * 4;
                                if let (Some(b0), Some(sz0)) = (
                                    read_cells(val, 0, ac),
                                    read_cells(val, (ac as usize) * 4, sc),
                                ) {
                                    s.intc_reg0_base = b0;
                                    s.intc_reg0_size = sz0;
                                }
                                if let Some((b1, sz1)) = val.get(..stride * 2).and_then(|pair| {
                                    read_cells(pair, stride, ac).zip(read_cells(
                                        pair,
                                        stride + (ac as usize) * 4,
                                        sc,
                                    ))
                                }) {
                                    s.intc_reg1_base = b1;
                                    s.intc_reg1_size = sz1;
                                }
                            }
                            _ => {}
                        }
                    } else if (depth == 2 || (depth == 3 && parent_node == "soc")) && cur_uart {
                        match pname {
                            "compatible" if s.uart_compat.is_none() => {
                                s.uart_compat = cstr_prefix(val);
                            }
                            "reg" if s.uart_base == 0 => {
                                let ac = s.address_cells;
                                let sc = s.size_cells;
                                if let (Some(b), Some(sz)) = (
                                    read_cells(val, 0, ac),
                                    read_cells(val, (ac as usize) * 4, sc),
                                ) {
                                    s.uart_base = b;
                                    s.uart_size = sz;
                                }
                            }
                            _ => {}
                        }
                    }
                }
                FDT_NOP => {}
                FDT_END => break,
                _ => return Err(ProtoError::InvalidSize { expected: 1, actual: token as usize }),
            }
        }
        Ok(s)
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use std::vec::Vec;

    use super::*;

    fn push_be32(out: &mut Vec<u8>, v: u32) {
        out.extend_from_slice(&v.to_be_bytes());
    }

    fn pad4(out: &mut Vec<u8>) {
        while !out.len().is_multiple_of(4) {
            out.push(0);
        }
    }

    fn build_sample_dtb() -> Vec<u8> {
        let mut strings = Vec::new();
        let mut add_str = |s: &str| -> u32 {
            let off = strings.len() as u32;
            strings.extend_from_slice(s.as_bytes());
            strings.push(0);
            off
        };
        let s_addr_cells = add_str("#address-cells");
        let s_size_cells = add_str("#size-cells");
        let s_model = add_str("model");
        let s_compat = add_str("compatible");
        let s_dev_type = add_str("device_type");
        let s_reg = add_str("reg");
        let s_bootargs = add_str("bootargs");
        let s_stdout = add_str("stdout-path");
        let s_method = add_str("method");
        let s_intc = add_str("interrupt-controller");

        let mut dt_struct = Vec::new();
        let begin_node = |buf: &mut Vec<u8>, name: &str| {
            push_be32(buf, FDT_BEGIN_NODE);
            buf.extend_from_slice(name.as_bytes());
            buf.push(0);
            pad4(buf);
        };
        let prop = |buf: &mut Vec<u8>, nameoff: u32, val: &[u8]| {
            push_be32(buf, FDT_PROP);
            push_be32(buf, val.len() as u32);
            push_be32(buf, nameoff);
            buf.extend_from_slice(val);
            pad4(buf);
        };

        begin_node(&mut dt_struct, "");
        prop(&mut dt_struct, s_addr_cells, &2u32.to_be_bytes());
        prop(&mut dt_struct, s_size_cells, &2u32.to_be_bytes());
        prop(&mut dt_struct, s_model, b"linux,dummy-virt\0");
        prop(&mut dt_struct, s_compat, b"linux,dummy-virt\0");

        begin_node(&mut dt_struct, "memory@40000000");
        prop(&mut dt_struct, s_dev_type, b"memory\0");
        let mut mem_reg = Vec::new();
        mem_reg.extend_from_slice(&0x4000_0000u64.to_be_bytes());
        mem_reg.extend_from_slice(&0x2000_0000u64.to_be_bytes());
        prop(&mut dt_struct, s_reg, &mem_reg);
        push_be32(&mut dt_struct, FDT_END_NODE);

        begin_node(&mut dt_struct, "chosen");
        prop(&mut dt_struct, s_bootargs, b"g2cf.mode=unikernel\0");
        prop(&mut dt_struct, s_stdout, b"/pl011@9000000\0");
        push_be32(&mut dt_struct, FDT_END_NODE);

        begin_node(&mut dt_struct, "psci");
        prop(&mut dt_struct, s_method, b"hvc\0");
        push_be32(&mut dt_struct, FDT_END_NODE);

        begin_node(&mut dt_struct, "intc@8000000");
        prop(&mut dt_struct, s_intc, &[]);
        prop(&mut dt_struct, s_compat, b"arm,gic-v3\0");
        let mut gic_reg = Vec::new();
        gic_reg.extend_from_slice(&0x0800_0000u64.to_be_bytes());
        gic_reg.extend_from_slice(&0x0001_0000u64.to_be_bytes());
        gic_reg.extend_from_slice(&0x080A_0000u64.to_be_bytes());
        gic_reg.extend_from_slice(&0x00F6_0000u64.to_be_bytes());
        prop(&mut dt_struct, s_reg, &gic_reg);
        push_be32(&mut dt_struct, FDT_END_NODE);

        begin_node(&mut dt_struct, "pl011@9000000");
        prop(&mut dt_struct, s_compat, b"arm,pl011\0");
        let mut uart_reg = Vec::new();
        uart_reg.extend_from_slice(&0x0900_0000u64.to_be_bytes());
        uart_reg.extend_from_slice(&0x0000_1000u64.to_be_bytes());
        prop(&mut dt_struct, s_reg, &uart_reg);
        push_be32(&mut dt_struct, FDT_END_NODE);

        begin_node(&mut dt_struct, "cpus");
        for n in ["cpu@0", "cpu@1"] {
            begin_node(&mut dt_struct, n);
            prop(&mut dt_struct, s_dev_type, b"cpu\0");
            prop(&mut dt_struct, s_compat, b"arm,cortex-a53\0");
            push_be32(&mut dt_struct, FDT_END_NODE);
        }
        push_be32(&mut dt_struct, FDT_END_NODE);

        push_be32(&mut dt_struct, FDT_END_NODE);
        push_be32(&mut dt_struct, FDT_END);

        let off_mem_rsvmap = FDT_HEADER_SIZE as u32;
        let off_dt_struct = off_mem_rsvmap + 16;
        let off_dt_strings = off_dt_struct + dt_struct.len() as u32;
        let totalsize = off_dt_strings + strings.len() as u32;

        let mut blob = Vec::new();
        push_be32(&mut blob, FDT_MAGIC);
        push_be32(&mut blob, totalsize);
        push_be32(&mut blob, off_dt_struct);
        push_be32(&mut blob, off_dt_strings);
        push_be32(&mut blob, off_mem_rsvmap);
        push_be32(&mut blob, 17);
        push_be32(&mut blob, 16);
        push_be32(&mut blob, 0);
        push_be32(&mut blob, strings.len() as u32);
        push_be32(&mut blob, dt_struct.len() as u32);
        blob.resize(off_dt_struct as usize, 0);
        blob.extend_from_slice(&dt_struct);
        blob.extend_from_slice(&strings);
        blob
    }

    #[test]
    fn summarize_virt_style_dtb() {
        let dtb = build_sample_dtb();
        let view = FdtView::parse(&dtb).expect("valid DTB");
        let s = view.summarize().expect("summarize ok");
        assert_eq!(s.model, Some("linux,dummy-virt"));
        assert_eq!(s.mem_base, 0x4000_0000);
        assert_eq!(s.mem_size, 0x2000_0000);
        assert_eq!(s.cpu_count, 2);
        assert_eq!(s.first_cpu_compat, Some("arm,cortex-a53"));
        assert_eq!(s.bootargs, Some("g2cf.mode=unikernel"));
        assert_eq!(s.stdout_path, Some("/pl011@9000000"));
        assert_eq!(s.psci_method, Some("hvc"));
        assert_eq!(s.intc_compat, Some("arm,gic-v3"));
        assert_eq!(s.intc_reg0_base, 0x0800_0000);
        assert_eq!(s.intc_reg1_base, 0x080A_0000);
        assert_eq!(s.uart_compat, Some("arm,pl011"));
        assert_eq!(s.uart_base, 0x0900_0000);
    }

    #[test]
    fn summarize_gaudi2_soc_nested_dtb() {
        let mut strings = Vec::new();
        let mut add_str = |s: &str| -> u32 {
            let off = strings.len() as u32;
            strings.extend_from_slice(s.as_bytes());
            strings.push(0);
            off
        };
        let s_ac = add_str("#address-cells");
        let s_sc = add_str("#size-cells");
        let s_model = add_str("model");
        let s_compat = add_str("compatible");
        let s_reg = add_str("reg");
        let s_intc = add_str("interrupt-controller");

        let mut st = Vec::new();
        let begin_node = |buf: &mut Vec<u8>, name: &str| {
            push_be32(buf, FDT_BEGIN_NODE);
            buf.extend_from_slice(name.as_bytes());
            buf.push(0);
            pad4(buf);
        };
        let prop = |buf: &mut Vec<u8>, nameoff: u32, val: &[u8]| {
            push_be32(buf, FDT_PROP);
            push_be32(buf, val.len() as u32);
            push_be32(buf, nameoff);
            buf.extend_from_slice(val);
            pad4(buf);
        };

        begin_node(&mut st, "");
        prop(&mut st, s_ac, &2u32.to_be_bytes());
        prop(&mut st, s_sc, &2u32.to_be_bytes());
        prop(&mut st, s_model, b"HabanaLabs Gaudi2 Board\0");
        prop(&mut st, s_compat, b"hbl,gaudi2\0");

        begin_node(&mut st, "soc");
        begin_node(&mut st, "interrupt-controller@3ffc800000");
        prop(&mut st, s_intc, &[]);
        prop(&mut st, s_compat, b"arm,gic-v3\0");
        let mut gic = Vec::new();
        gic.extend_from_slice(&0x003F_FC80_0000u64.to_be_bytes());
        gic.extend_from_slice(&0x0002_0000u64.to_be_bytes());
        gic.extend_from_slice(&0x003F_FC84_0000u64.to_be_bytes());
        gic.extend_from_slice(&0x0004_0000u64.to_be_bytes());
        prop(&mut st, s_reg, &gic);
        push_be32(&mut st, FDT_END_NODE);

        begin_node(&mut st, "serial@3ffcc45000");
        prop(&mut st, s_compat, b"arm,cmsdk-abp-uart\0arm,mps2-uart\0");
        let mut uart = Vec::new();
        uart.extend_from_slice(&0x003F_FCC4_5000u64.to_be_bytes());
        uart.extend_from_slice(&0x0000_1000u64.to_be_bytes());
        prop(&mut st, s_reg, &uart);
        push_be32(&mut st, FDT_END_NODE);
        push_be32(&mut st, FDT_END_NODE);

        begin_node(&mut st, "memory@8000000000");
        let mut mem = Vec::new();
        mem.extend_from_slice(&0x0080_0000_0000u64.to_be_bytes());
        mem.extend_from_slice(&0x0500_0000u64.to_be_bytes());
        prop(&mut st, s_reg, &mem);
        push_be32(&mut st, FDT_END_NODE);

        push_be32(&mut st, FDT_END_NODE);
        push_be32(&mut st, FDT_END);

        let off_rsv = FDT_HEADER_SIZE as u32;
        let off_struct = off_rsv + 16;
        let off_str = off_struct + st.len() as u32;
        let totalsize = off_str + strings.len() as u32;
        let mut blob = Vec::new();
        push_be32(&mut blob, FDT_MAGIC);
        push_be32(&mut blob, totalsize);
        push_be32(&mut blob, off_struct);
        push_be32(&mut blob, off_str);
        push_be32(&mut blob, off_rsv);
        push_be32(&mut blob, 17);
        push_be32(&mut blob, 16);
        push_be32(&mut blob, 0);
        push_be32(&mut blob, strings.len() as u32);
        push_be32(&mut blob, st.len() as u32);
        blob.resize(off_struct as usize, 0);
        blob.extend_from_slice(&st);
        blob.extend_from_slice(&strings);

        let view = FdtView::parse(&blob).unwrap();
        let s = view.summarize().unwrap();
        assert_eq!(s.model, Some("HabanaLabs Gaudi2 Board"));
        assert_eq!(s.mem_base, 0x0080_0000_0000);
        assert_eq!(s.mem_size, 0x0500_0000);
        assert_eq!(s.intc_compat, Some("arm,gic-v3"));
        assert_eq!(s.intc_reg0_base, 0x003F_FC80_0000);
        assert_eq!(s.intc_reg1_base, 0x003F_FC84_0000);
        assert_eq!(s.uart_compat, Some("arm,cmsdk-abp-uart"));
        assert_eq!(s.uart_base, 0x003F_FCC4_5000);
    }

    #[test]
    fn reject_corrupt_fdt_magic_and_truncation() {
        let mut dtb = build_sample_dtb();
        assert!(matches!(
            FdtView::parse(&dtb[..dtb.len() - 4]),
            Err(ProtoError::InvalidSize { .. })
        ));
        dtb[0] = 0xAA;
        assert!(matches!(
            FdtView::parse(&dtb),
            Err(ProtoError::InvalidMagic { .. })
        ));
    }
}
