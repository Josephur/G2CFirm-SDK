//! Integration audit for `g2cf_proto::fdt` (DTB / FIT parser).
//!
//! Builds real Flattened Device Tree blobs byte-by-byte (big-endian tokens,
//! string table, 40-byte header) and exercises the public
//! `FdtHeader::parse` / `FdtView::parse` / `FdtView::summarize` /
//! `FdtView::from_raw_ptr` surface from outside the crate. Expected values
//! are hand-derived from the builder inputs below, not copied from the
//! parser's own in-module fixtures.

use g2cf_proto::ProtoError;
use g2cf_proto::fdt::{FDT_HEADER_SIZE, FDT_MAGIC, FdtHeader, FdtView, MAX_FDT_BYTES};

const FDT_BEGIN_NODE: u32 = 1;
const FDT_END_NODE: u32 = 2;
const FDT_PROP: u32 = 3;
const FDT_END: u32 = 9;

const HDR_TOTALSIZE: usize = 4;
const HDR_OFF_DT_STRUCT: usize = 8;
const HDR_OFF_DT_STRINGS: usize = 12;
const HDR_VERSION: usize = 20;
const HDR_SIZE_DT_STRINGS: usize = 32;
const HDR_SIZE_DT_STRUCT: usize = 36;

fn push_be32(out: &mut Vec<u8>, value: u32) {
    out.extend_from_slice(&value.to_be_bytes());
}

fn pad4(out: &mut Vec<u8>) {
    while !out.len().is_multiple_of(4) {
        out.push(0);
    }
}

fn patch_be32(blob: &mut [u8], offset: usize, value: u32) {
    blob[offset..offset + 4].copy_from_slice(&value.to_be_bytes());
}

#[derive(Default)]
struct StringTable {
    bytes: Vec<u8>,
    entries: Vec<(String, u32)>,
}

impl StringTable {
    fn intern(&mut self, name: &str) -> u32 {
        if let Some((_, offset)) = self.entries.iter().find(|(entry, _)| entry == name) {
            return *offset;
        }
        let offset = u32::try_from(self.bytes.len()).expect("string table fits in u32");
        self.entries.push((name.to_owned(), offset));
        self.bytes.extend_from_slice(name.as_bytes());
        self.bytes.push(0);
        offset
    }
}

#[derive(Default)]
struct StructBuilder {
    bytes: Vec<u8>,
}

impl StructBuilder {
    fn begin_node(&mut self, name: &str) {
        push_be32(&mut self.bytes, FDT_BEGIN_NODE);
        self.bytes.extend_from_slice(name.as_bytes());
        self.bytes.push(0);
        pad4(&mut self.bytes);
    }

    fn end_node(&mut self) {
        push_be32(&mut self.bytes, FDT_END_NODE);
    }

    fn end(&mut self) {
        push_be32(&mut self.bytes, FDT_END);
    }

    fn token(&mut self, token: u32) {
        push_be32(&mut self.bytes, token);
    }

    fn prop(&mut self, nameoff: u32, value: &[u8]) {
        push_be32(&mut self.bytes, FDT_PROP);
        push_be32(
            &mut self.bytes,
            u32::try_from(value.len()).expect("property fits in u32"),
        );
        push_be32(&mut self.bytes, nameoff);
        self.bytes.extend_from_slice(value);
        pad4(&mut self.bytes);
    }

    fn prop_named(&mut self, strings: &mut StringTable, name: &str, value: &[u8]) {
        let nameoff = strings.intern(name);
        self.prop(nameoff, value);
    }

    fn prop_u32(&mut self, strings: &mut StringTable, name: &str, value: u32) {
        self.prop_named(strings, name, &value.to_be_bytes());
    }

    fn prop_str(&mut self, strings: &mut StringTable, name: &str, value: &str) {
        let mut bytes = value.as_bytes().to_vec();
        bytes.push(0);
        self.prop_named(strings, name, &bytes);
    }

    fn raw_prop_header(&mut self, nameoff: u32, len: u32) {
        push_be32(&mut self.bytes, FDT_PROP);
        push_be32(&mut self.bytes, len);
        push_be32(&mut self.bytes, nameoff);
    }
}

fn cell_bytes(value: u64, cells: u32) -> Vec<u8> {
    match cells {
        1 => u32::try_from(value)
            .expect("1-cell value fits in u32")
            .to_be_bytes()
            .to_vec(),
        2 => value.to_be_bytes().to_vec(),
        other => panic!("unsupported cell count {other}"),
    }
}

fn reg_bytes(pairs: &[(u64, u64)], address_cells: u32, size_cells: u32) -> Vec<u8> {
    let mut out = Vec::new();
    for &(base, size) in pairs {
        out.extend_from_slice(&cell_bytes(base, address_cells));
        out.extend_from_slice(&cell_bytes(size, size_cells));
    }
    out
}

fn assemble(strings: &StringTable, structure: &StructBuilder) -> Vec<u8> {
    let off_mem_rsvmap = u32::try_from(FDT_HEADER_SIZE).expect("header size fits in u32");
    let off_dt_struct = off_mem_rsvmap + 16;
    let off_dt_strings =
        off_dt_struct + u32::try_from(structure.bytes.len()).expect("struct fits in u32");
    let totalsize =
        off_dt_strings + u32::try_from(strings.bytes.len()).expect("strings fit in u32");

    let mut blob = Vec::new();
    push_be32(&mut blob, FDT_MAGIC);
    push_be32(&mut blob, totalsize);
    push_be32(&mut blob, off_dt_struct);
    push_be32(&mut blob, off_dt_strings);
    push_be32(&mut blob, off_mem_rsvmap);
    push_be32(&mut blob, 17);
    push_be32(&mut blob, 16);
    push_be32(&mut blob, 0);
    push_be32(
        &mut blob,
        u32::try_from(strings.bytes.len()).expect("strings fit in u32"),
    );
    push_be32(
        &mut blob,
        u32::try_from(structure.bytes.len()).expect("struct fits in u32"),
    );
    blob.resize(off_dt_struct as usize, 0);
    blob.extend_from_slice(&structure.bytes);
    blob.extend_from_slice(&strings.bytes);
    assert_eq!(blob.len(), totalsize as usize);
    blob
}

/// QEMU-virt style 2-cell DTB: 4 CPUs, GIC with two reg pairs, PL011 UART.
fn build_qemu_virt_dtb() -> Vec<u8> {
    let mut strings = StringTable::default();
    let mut st = StructBuilder::default();

    st.begin_node("");
    st.prop_u32(&mut strings, "#address-cells", 2);
    st.prop_u32(&mut strings, "#size-cells", 2);
    st.prop_str(&mut strings, "model", "g2cf,qemu-virt-audit");
    st.prop_str(&mut strings, "compatible", "g2cf,qemu-virt-audit");

    st.begin_node("memory@40000000");
    st.prop_str(&mut strings, "device_type", "memory");
    st.prop_named(
        &mut strings,
        "reg",
        &reg_bytes(&[(0x4000_0000, 0x8000_0000)], 2, 2),
    );
    st.end_node();

    st.begin_node("chosen");
    st.prop_str(
        &mut strings,
        "bootargs",
        "console=ttyAMA0 root=/dev/vda rw g2cf.mode=audit",
    );
    st.prop_str(&mut strings, "stdout-path", "/pl011@9000000");
    st.prop_named(&mut strings, "rng-seed", &[0x5A_u8; 32]);
    st.end_node();

    st.begin_node("psci");
    st.prop_str(&mut strings, "compatible", "arm,psci-1.0");
    st.prop_str(&mut strings, "method", "smc");
    st.end_node();

    st.begin_node("intc@8000000");
    st.prop_named(&mut strings, "interrupt-controller", &[]);
    st.prop_str(&mut strings, "compatible", "arm,gic-v3");
    st.prop_named(
        &mut strings,
        "reg",
        &reg_bytes(
            &[(0x0800_0000, 0x0001_0000), (0x080A_0000, 0x00F6_0000)],
            2,
            2,
        ),
    );
    st.end_node();

    st.begin_node("pl011@9000000");
    st.prop_str(&mut strings, "compatible", "arm,pl011");
    st.prop_named(
        &mut strings,
        "reg",
        &reg_bytes(&[(0x0900_0000, 0x0000_1000)], 2, 2),
    );
    st.end_node();

    st.begin_node("cpus");
    st.prop_u32(&mut strings, "#address-cells", 1);
    st.prop_u32(&mut strings, "#size-cells", 0);
    for (index, name) in ["cpu@0", "cpu@1", "cpu@2", "cpu@3"].iter().enumerate() {
        st.begin_node(name);
        st.prop_str(&mut strings, "device_type", "cpu");
        st.prop_str(&mut strings, "compatible", "arm,cortex-a72");
        let reg = u32::try_from(index).expect("cpu index fits in u32");
        st.prop_named(&mut strings, "reg", &reg.to_be_bytes());
        st.end_node();
    }
    st.end_node();

    st.end_node();
    st.end();
    assemble(&strings, &st)
}

/// 1-cell DTB: every `reg` entry is a pair of single `u32` cells.
fn build_one_cell_dtb() -> Vec<u8> {
    let mut strings = StringTable::default();
    let mut st = StructBuilder::default();

    st.begin_node("");
    st.prop_u32(&mut strings, "#address-cells", 1);
    st.prop_u32(&mut strings, "#size-cells", 1);
    st.prop_str(&mut strings, "model", "g2cf,one-cell-audit");
    st.prop_str(&mut strings, "compatible", "g2cf,one-cell-audit");

    st.begin_node("memory@40000000");
    st.prop_str(&mut strings, "device_type", "memory");
    st.prop_named(
        &mut strings,
        "reg",
        &reg_bytes(&[(0x4000_0000, 0x1000_0000)], 1, 1),
    );
    st.end_node();

    st.begin_node("chosen");
    st.prop_str(&mut strings, "bootargs", "console=ttyAMA0 g2cf.cells=1");
    st.end_node();

    st.begin_node("intc@8000000");
    st.prop_named(&mut strings, "interrupt-controller", &[]);
    st.prop_str(&mut strings, "compatible", "arm,gic-v2");
    st.prop_named(
        &mut strings,
        "reg",
        &reg_bytes(
            &[(0x0800_0000, 0x0001_0000), (0x080A_0000, 0x00F6_0000)],
            1,
            1,
        ),
    );
    st.end_node();

    st.begin_node("pl011@9000000");
    st.prop_str(&mut strings, "compatible", "arm,pl011");
    st.prop_named(
        &mut strings,
        "reg",
        &reg_bytes(&[(0x0900_0000, 0x0000_1000)], 1, 1),
    );
    st.end_node();

    st.end_node();
    st.end();
    assemble(&strings, &st)
}

/// FIT container style DTB: `/images/{kernel-1,fdt-1,ramdisk-1}`.
fn build_fit_dtb() -> Vec<u8> {
    let mut strings = StringTable::default();
    let mut st = StructBuilder::default();

    st.begin_node("");
    st.prop_u32(&mut strings, "#address-cells", 2);
    st.prop_u32(&mut strings, "#size-cells", 2);
    st.prop_str(&mut strings, "model", "g2cf,fit-audit");
    st.prop_str(&mut strings, "compatible", "g2cf,fit-audit");

    st.begin_node("images");
    for (name, kind, description) in [
        ("kernel-1", "kernel", "G2CF kernel image"),
        ("fdt-1", "flat_dt", "G2CF device tree"),
        ("ramdisk-1", "ramdisk", "G2CF ramdisk"),
    ] {
        st.begin_node(name);
        st.prop_str(&mut strings, "description", description);
        st.prop_str(&mut strings, "type", kind);
        st.end_node();
    }
    st.end_node();

    st.begin_node("configurations");
    st.begin_node("conf-1");
    st.prop_str(&mut strings, "description", "G2CF default configuration");
    st.prop_str(&mut strings, "kernel", "kernel-1");
    st.prop_str(&mut strings, "fdt", "fdt-1");
    st.prop_str(&mut strings, "ramdisk", "ramdisk-1");
    st.end_node();
    st.end_node();

    st.end_node();
    st.end();
    assemble(&strings, &st)
}

/// Byte buffer backed by `u32` words, so its pointer is 4-byte aligned.
struct AlignedDtb {
    words: Vec<u32>,
    len: usize,
}

impl AlignedDtb {
    fn new(bytes: &[u8]) -> Self {
        let mut words = vec![0_u32; bytes.len().div_ceil(4)];
        for (index, chunk) in bytes.chunks(4).enumerate() {
            let mut word = [0_u8; 4];
            word[..chunk.len()].copy_from_slice(chunk);
            words[index] = u32::from_ne_bytes(word);
        }
        Self {
            words,
            len: bytes.len(),
        }
    }

    fn as_ptr(&self) -> *const u8 {
        self.words.as_ptr().cast::<u8>()
    }
}

// ---------------------------------------------------------------------------
// 1. Valid 2-cell QEMU-virt style DTB
// ---------------------------------------------------------------------------

#[test]
fn header_parse_qemu_virt_fields() {
    let dtb = build_qemu_virt_dtb();
    let header = FdtHeader::parse(&dtb).expect("valid header");
    assert_eq!(header.magic, FDT_MAGIC);
    assert_eq!(header.totalsize as usize, dtb.len());
    assert_eq!(header.off_dt_struct as usize, FDT_HEADER_SIZE + 16);
    assert_eq!(header.off_mem_rsvmap as usize, FDT_HEADER_SIZE);
    assert_eq!(header.version, 17);
    assert_eq!(header.last_comp_version, 16);
    assert_eq!(header.boot_cpuid_phys, 0);
    assert_eq!(
        header.off_dt_struct + header.size_dt_struct,
        header.off_dt_strings
    );
    assert_eq!(
        header.off_dt_strings + header.size_dt_strings,
        header.totalsize
    );
    assert!(header.size_dt_struct > 0);
    assert!(header.size_dt_strings > 0);
}

#[test]
fn fdt_view_parse_qemu_virt_header_and_bytes() {
    let dtb = build_qemu_virt_dtb();
    let view = FdtView::parse(&dtb).expect("valid DTB");
    assert_eq!(view.header(), FdtHeader::parse(&dtb).expect("valid header"));
    assert_eq!(view.as_bytes(), dtb.as_slice());
    assert_eq!(view.as_bytes().len(), dtb.len());
}

#[test]
fn fdt_view_parse_ignores_trailing_bytes_beyond_totalsize() {
    let dtb = build_qemu_virt_dtb();
    let mut extended = dtb.clone();
    extended.extend_from_slice(&[0xEE_u8; 16]);
    let view = FdtView::parse(&extended).expect("totalsize bounds the view");
    assert_eq!(view.as_bytes().len(), dtb.len());
    assert_eq!(view.as_bytes(), dtb.as_slice());
}

#[test]
fn qemu_virt_two_cell_summary() {
    let dtb = build_qemu_virt_dtb();
    let view = FdtView::parse(&dtb).expect("valid DTB");
    let s = view.summarize().expect("summarize succeeds");
    assert_eq!(s.header.magic, FDT_MAGIC);
    assert_eq!(s.address_cells, 2);
    assert_eq!(s.size_cells, 2);
    assert_eq!(s.model, Some("g2cf,qemu-virt-audit"));
    assert_eq!(s.compatible, Some("g2cf,qemu-virt-audit"));
    assert_eq!(s.node_count, 11);
    assert_eq!(s.prop_count, 30);
    assert_eq!(s.mem_base, 0x4000_0000);
    assert_eq!(s.mem_size, 0x8000_0000);
    assert_eq!(
        s.bootargs,
        Some("console=ttyAMA0 root=/dev/vda rw g2cf.mode=audit")
    );
    assert_eq!(s.stdout_path, Some("/pl011@9000000"));
    assert_eq!(s.rng_seed_len, 32);
    assert_eq!(s.cpu_count, 4);
    assert_eq!(s.first_cpu_compat, Some("arm,cortex-a72"));
    assert_eq!(s.psci_method, Some("smc"));
    assert_eq!(s.intc_compat, Some("arm,gic-v3"));
    assert_eq!(s.intc_reg0_base, 0x0800_0000);
    assert_eq!(s.intc_reg0_size, 0x0001_0000);
    assert_eq!(s.intc_reg1_base, 0x080A_0000);
    assert_eq!(s.intc_reg1_size, 0x00F6_0000);
    assert_eq!(s.uart_compat, Some("arm,pl011"));
    assert_eq!(s.uart_base, 0x0900_0000);
    assert_eq!(s.uart_size, 0x0000_1000);
    assert_eq!(s.fit_image_count, 0);
}

// ---------------------------------------------------------------------------
// 2. Valid 1-cell DTB
// ---------------------------------------------------------------------------

#[test]
fn one_cell_summary_addresses() {
    let dtb = build_one_cell_dtb();
    let view = FdtView::parse(&dtb).expect("valid 1-cell DTB");
    let s = view.summarize().expect("summarize succeeds");
    assert_eq!(s.address_cells, 1);
    assert_eq!(s.size_cells, 1);
    assert_eq!(s.model, Some("g2cf,one-cell-audit"));
    assert_eq!(s.compatible, Some("g2cf,one-cell-audit"));
    assert_eq!(s.node_count, 5);
    assert_eq!(s.prop_count, 12);
    assert_eq!(s.mem_base, 0x4000_0000);
    assert_eq!(s.mem_size, 0x1000_0000);
    assert_eq!(s.bootargs, Some("console=ttyAMA0 g2cf.cells=1"));
    assert_eq!(s.intc_compat, Some("arm,gic-v2"));
    assert_eq!(s.intc_reg0_base, 0x0800_0000);
    assert_eq!(s.intc_reg0_size, 0x0001_0000);
    assert_eq!(s.intc_reg1_base, 0x080A_0000);
    assert_eq!(s.intc_reg1_size, 0x00F6_0000);
    assert_eq!(s.uart_compat, Some("arm,pl011"));
    assert_eq!(s.uart_base, 0x0900_0000);
    assert_eq!(s.uart_size, 0x0000_1000);
    assert_eq!(s.cpu_count, 0);
    assert_eq!(s.fit_image_count, 0);
}

// ---------------------------------------------------------------------------
// 3. FIT container style DTB
// ---------------------------------------------------------------------------

#[test]
fn fit_container_counts_three_images() {
    let dtb = build_fit_dtb();
    let view = FdtView::parse(&dtb).expect("valid FIT DTB");
    let s = view.summarize().expect("summarize succeeds");
    assert_eq!(s.fit_image_count, 3);
    assert_eq!(s.node_count, 7);
    assert_eq!(s.prop_count, 14);
    assert_eq!(s.model, Some("g2cf,fit-audit"));
    assert_eq!(s.mem_size, 0);
    assert_eq!(s.cpu_count, 0);
}

// ---------------------------------------------------------------------------
// 4. FdtView::from_raw_ptr
// ---------------------------------------------------------------------------

#[test]
fn from_raw_ptr_null_is_out_of_range() {
    // SAFETY: null is the documented error case; nothing is dereferenced.
    let result = unsafe { FdtView::from_raw_ptr(core::ptr::null()) };
    assert!(
        matches!(result, Err(ProtoError::OutOfRange)),
        "null pointer must yield OutOfRange, got {result:?}"
    );
}

#[test]
fn from_raw_ptr_bad_magic() {
    let mut header = vec![0_u8; FDT_HEADER_SIZE];
    patch_be32(&mut header, 0, 0xDEAD_BEEF);
    patch_be32(
        &mut header,
        HDR_TOTALSIZE,
        u32::try_from(FDT_HEADER_SIZE).expect("header size fits in u32"),
    );
    // SAFETY: header lives for the call and is readable for 40 bytes.
    let result = unsafe { FdtView::from_raw_ptr(header.as_ptr()) };
    assert!(
        matches!(
            result,
            Err(ProtoError::InvalidMagic {
                expected,
                actual
            }) if expected == FDT_MAGIC && actual == 0xDEAD_BEEF
        ),
        "bad magic must yield InvalidMagic, got {result:?}"
    );
}

#[test]
fn from_raw_ptr_totalsize_above_max_is_invalid_size() {
    let oversized = u32::try_from(MAX_FDT_BYTES + 1).expect("MAX + 1 fits in u32");
    let mut header = vec![0_u8; FDT_HEADER_SIZE];
    patch_be32(&mut header, 0, FDT_MAGIC);
    patch_be32(&mut header, HDR_TOTALSIZE, oversized);
    // SAFETY: only the 40-byte header is read before the size check fires.
    let result = unsafe { FdtView::from_raw_ptr(header.as_ptr()) };
    assert!(
        matches!(
            result,
            Err(ProtoError::InvalidSize {
                expected,
                actual
            }) if expected == MAX_FDT_BYTES && actual == MAX_FDT_BYTES + 1
        ),
        "oversized totalsize must yield InvalidSize, got {result:?}"
    );
}

#[test]
fn from_raw_ptr_valid_aligned_roundtrip() {
    let dtb = build_qemu_virt_dtb();
    let aligned = AlignedDtb::new(&dtb);
    assert_eq!(aligned.len, dtb.len());
    assert_eq!(aligned.words.as_ptr().addr() % 4, 0);
    // SAFETY: aligned owns a readable copy of the full DTB for this call.
    let view = unsafe { FdtView::from_raw_ptr(aligned.as_ptr()) }.expect("aligned DTB parses");
    assert_eq!(view.header().magic, FDT_MAGIC);
    assert_eq!(view.header().totalsize as usize, dtb.len());
    assert_eq!(view.as_bytes(), dtb.as_slice());
    let s = view.summarize().expect("summarize succeeds");
    assert_eq!(s.mem_base, 0x4000_0000);
    assert_eq!(s.mem_size, 0x8000_0000);
    assert_eq!(s.cpu_count, 4);
    assert_eq!(s.uart_base, 0x0900_0000);
}

// ---------------------------------------------------------------------------
// 5. Error cases
// ---------------------------------------------------------------------------

#[test]
fn header_parse_truncated_buffer() {
    assert!(matches!(
        FdtHeader::parse(&[]),
        Err(ProtoError::BufferTooSmall {
            expected: FDT_HEADER_SIZE,
            actual: 0
        })
    ));
    assert!(matches!(
        FdtHeader::parse(&[0_u8; 10]),
        Err(ProtoError::BufferTooSmall {
            expected: FDT_HEADER_SIZE,
            actual: 10
        })
    ));
    let dtb = build_qemu_virt_dtb();
    let short = &dtb[..FDT_HEADER_SIZE - 1];
    assert!(matches!(
        FdtHeader::parse(short),
        Err(ProtoError::BufferTooSmall {
            expected: FDT_HEADER_SIZE,
            actual: 39
        })
    ));
    assert!(matches!(
        FdtView::parse(short),
        Err(ProtoError::BufferTooSmall { .. })
    ));
}

#[test]
fn header_parse_bad_magic_and_oversized_blob() {
    let dtb = build_qemu_virt_dtb();
    let mut bad_magic = dtb.clone();
    patch_be32(&mut bad_magic, 0, 0x0BAD_F00D);
    assert!(matches!(
        FdtHeader::parse(&bad_magic),
        Err(ProtoError::InvalidMagic {
            expected,
            actual
        }) if expected == FDT_MAGIC && actual == 0x0BAD_F00D
    ));
    assert!(matches!(
        FdtView::parse(&bad_magic),
        Err(ProtoError::InvalidMagic { .. })
    ));
    // Dropping trailing bytes makes totalsize exceed the supplied slice.
    let truncated = &dtb[..dtb.len() - 4];
    assert!(matches!(
        FdtView::parse(truncated),
        Err(ProtoError::InvalidSize { .. })
    ));
}

#[test]
fn header_parse_rejects_version_below_16() {
    for version in [0_u32, 3, 15] {
        let mut dtb = build_qemu_virt_dtb();
        patch_be32(&mut dtb, HDR_VERSION, version);
        assert!(
            matches!(
                FdtHeader::parse(&dtb),
                Err(ProtoError::UnsupportedVersion {
                    expected: 17,
                    actual
                }) if actual == version
            ),
            "version {version} must be rejected"
        );
        assert!(
            matches!(
                FdtView::parse(&dtb),
                Err(ProtoError::UnsupportedVersion { .. })
            ),
            "version {version} must be rejected by FdtView::parse"
        );
    }
}

#[test]
fn header_parse_accepts_version_16() {
    let mut dtb = build_qemu_virt_dtb();
    patch_be32(&mut dtb, HDR_VERSION, 16);
    let header = FdtHeader::parse(&dtb).expect("version 16 is the minimum supported");
    assert_eq!(header.version, 16);
}

#[test]
fn parse_rejects_off_dt_struct_below_header_size() {
    for off_dt_struct in [0_u32, 20, 39] {
        let mut dtb = build_qemu_virt_dtb();
        patch_be32(&mut dtb, HDR_OFF_DT_STRUCT, off_dt_struct);
        assert!(
            matches!(FdtHeader::parse(&dtb), Err(ProtoError::OutOfRange)),
            "off_dt_struct {off_dt_struct} must yield OutOfRange"
        );
        assert!(
            matches!(FdtView::parse(&dtb), Err(ProtoError::OutOfRange)),
            "off_dt_struct {off_dt_struct} must yield OutOfRange"
        );
    }
}

#[test]
fn parse_rejects_struct_block_overflow() {
    let mut dtb = build_qemu_virt_dtb();
    patch_be32(&mut dtb, HDR_SIZE_DT_STRUCT, u32::MAX);
    assert!(matches!(
        FdtHeader::parse(&dtb),
        Err(ProtoError::OutOfRange)
    ));
    assert!(matches!(FdtView::parse(&dtb), Err(ProtoError::OutOfRange)));
}

#[test]
fn parse_rejects_strings_block_overflow() {
    let mut dtb = build_qemu_virt_dtb();
    patch_be32(&mut dtb, HDR_SIZE_DT_STRINGS, u32::MAX);
    assert!(matches!(
        FdtHeader::parse(&dtb),
        Err(ProtoError::OutOfRange)
    ));
    assert!(matches!(FdtView::parse(&dtb), Err(ProtoError::OutOfRange)));

    let mut dtb_strings_off = build_qemu_virt_dtb();
    let blob_len = u32::try_from(dtb_strings_off.len()).expect("length fits in u32");
    patch_be32(&mut dtb_strings_off, HDR_OFF_DT_STRINGS, blob_len);
    assert!(matches!(
        FdtView::parse(&dtb_strings_off),
        Err(ProtoError::OutOfRange)
    ));
}

#[test]
fn summarize_rejects_prop_value_overflow() {
    let mut strings = StringTable::default();
    let nameoff = strings.intern("reg");
    let mut st = StructBuilder::default();
    st.begin_node("");
    st.raw_prop_header(nameoff, 0x1000);
    st.end_node();
    st.end();
    let dtb = assemble(&strings, &st);
    let view = FdtView::parse(&dtb).expect("header is well-formed");
    assert!(matches!(view.summarize(), Err(ProtoError::OutOfRange)));
}

#[test]
fn summarize_rejects_unbalanced_end_node() {
    let mut strings = StringTable::default();
    let mut st = StructBuilder::default();
    st.begin_node("");
    st.prop_u32(&mut strings, "#address-cells", 2);
    st.end_node();
    // Extra FDT_END_NODE with depth already back at zero.
    st.end_node();
    st.end();
    let dtb = assemble(&strings, &st);
    let view = FdtView::parse(&dtb).expect("header is well-formed");
    assert!(matches!(view.summarize(), Err(ProtoError::OutOfRange)));
}

#[test]
fn summarize_rejects_unknown_structural_token() {
    let strings = StringTable::default();
    let mut st = StructBuilder::default();
    st.begin_node("");
    st.token(0xFF);
    st.end_node();
    st.end();
    let dtb = assemble(&strings, &st);
    let view = FdtView::parse(&dtb).expect("header is well-formed");
    assert!(
        matches!(
            view.summarize(),
            Err(ProtoError::InvalidSize {
                expected: 1,
                actual: 0xFF
            })
        ),
        "unknown token must yield InvalidSize, got {:?}",
        view.summarize()
    );
}
