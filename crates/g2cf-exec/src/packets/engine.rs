// SPDX-License-Identifier: MIT OR Apache-2.0
//! Static QMAN programs and ARC ECB lists. Each switch transfers hardware
//! queue ownership. The ECB yield bit separately selects the ARC parser.

use super::{Group, PacketError, Result, device_span};

pub(super) const ALL: u32 = 0xfe;
pub(super) const CHUNK_WORDS: usize = 64;
const LIST_START: u32 = (256 << 8) | (1 << 5);
pub(super) const NOP: u32 = 1;
pub(super) const YIELD: u32 = 1 << 4;
pub(super) const SWITCH: u32 = 1 << 8;

/// One static-only QMAN NOP. The enclosing ECB provides the switch.
pub const fn qman_nop() -> [u32; 2] {
    [0, 0x0a00_0000]
}

/// Hardware common-clock timestamp write via `PACKET_MSG_LONG` (`opcode = 3`,
/// `op = 1`, Tier B `gaudi2_packets.h`). Writes the low 32 bits of the
/// 50 MHz counter to `addr`. The next word remains untouched on HL-225
/// (Tier A width probe in DIRECT_SCAL_QUEUE_REPLAY.md).
///
/// Set `engine_barrier = false` (`MB=1, EB=0`, `ctl = 0x8310_0000`) to capture
/// a start timestamp before engine commit, and `engine_barrier = true`
/// (`MB=1, EB=1`, `ctl = 0xa310_0000`) after commit so QMAN stalls until engine
/// completion. The two samples include descriptor and queue latency.
#[cfg(any(test, all(target_os = "linux", target_arch = "x86_64")))]
pub(super) fn qman_timestamp(addr: u64, engine_barrier: bool) -> Result<[u32; 4]> {
    if !addr.is_multiple_of(8) || !device_span(addr, 8) {
        return Err(PacketError::Address);
    }
    let ctl = (1 << 31) | (u32::from(engine_barrier) << 29) | (3 << 24) | (1 << 20);
    Ok([0, ctl, addr as u32, (addr >> 32) as u32])
}

const MME_DESC_BASE: u32 = 0xb008;
const MME_DESC_QWORDS: usize = 91;
// Tier B specs/gaudi2/mme.h + firmware/g2cf-arc-mme/mme_hw.h:
// ARCH_SYNC_OBJ_ADDR0 (0xb14c = 0xb008 + 4 * 81) and
// ARCH_SYNC_OBJ_ADDR1 (0xb154 = 0xb008 + 4 * 83) are unconditionally written
// by ARC WD_FENCE_AND_EXE before CMD_COMMIT.
const MME_SYNC_OBJ_ADDR0_WORD: usize = 81;
const MME_SYNC_OBJ_ADDR1_WORD: usize = 83;
// Tier B gaudi2_packets.h packet_nop: opcode = 0x0a, MB = 1, SWTC = 1, EB = 0, pred = 0.
const QMAN_NOP_SWITCH: [u32; 2] = [0, (1 << 31) | (1 << 30) | (0x0a << 24)];

fn validate_mme_addresses(desc: &[u32; 182]) -> Result<()> {
    // COut1 is unused. COut0, A and B must be populated before submission.
    if desc[0..2] != [0, 0] {
        return Err(PacketError::Address);
    }
    for pair in desc[2..8].chunks_exact(2) {
        if !device_span(u64::from(pair[0]) | (u64::from(pair[1]) << 32), 1) {
            return Err(PacketError::Address);
        }
    }
    Ok(())
}

pub(super) fn validate_stock_mme_descriptor(desc: &[u32; 182]) -> Result<()> {
    validate_mme_addresses(desc)?;
    if desc[MME_SYNC_OBJ_ADDR0_WORD] != 0 || desc[MME_SYNC_OBJ_ADDR1_WORD] != 0 {
        return Err(PacketError::Job);
    }
    Ok(())
}

/// Build a single WREG_BULK for an absolute-address MME descriptor from
/// g2cf-mme-desc. Addresses are checked here, matrix geometry and ownership
/// must already have been validated. The ARC supplies sync addresses and
/// commit. The status and command words at 0xb000 and 0xb004 stay untouched.
pub fn mme_program(desc: &[u32; 182]) -> Result<Vec<u32>> {
    validate_mme_addresses(desc)?;
    let mut program = Vec::with_capacity(184);
    // Size in qwords. MB=1, SWTC=1, EB=0, predicate=0.
    program.extend([
        MME_DESC_QWORDS as u32,
        (1 << 31) | (1 << 30) | (2 << 24) | (MME_DESC_BASE << 8),
    ]);
    program.extend_from_slice(desc);
    Ok(program)
}

/// Like [`mme_program`], replacing any `COut0` (`0xb010`), `A` (`0xb018`), or
/// `B` (`0xb020`) base address that falls inside `bases` with a
/// `PACKET_WREG_64_SHORT` / `PACKET_WREG_64_LONG` write relative to the
/// corresponding `QMAN_WR64_BASE_ADDR` slot. Returns `(words, used_dynamic)`.
pub(crate) fn mme_program_with_bases(
    desc: &[u32; 182],
    bases: Option<&super::dag::DynamicBaseLayout>,
) -> Result<(Vec<u32>, bool)> {
    let Some(layout) = bases else {
        return Ok((mme_program(desc)?, false));
    };
    validate_mme_addresses(desc)?;
    let addrs = [
        (
            g2cf_proto::qman::MME_ARCH_BASE_ADDR_COUT0,
            u64::from(desc[2]) | (u64::from(desc[3]) << 32),
        ),
        (
            g2cf_proto::qman::MME_ARCH_BASE_ADDR_A,
            u64::from(desc[4]) | (u64::from(desc[5]) << 32),
        ),
        (
            g2cf_proto::qman::MME_ARCH_BASE_ADDR_B,
            u64::from(desc[6]) | (u64::from(desc[7]) << 32),
        ),
    ];
    let any_dynamic = addrs
        .iter()
        .any(|&(_, a)| layout.resolve_addr(a).is_some());
    if !any_dynamic {
        return Ok((mme_program(desc)?, false));
    }
    let mut program = Vec::with_capacity(192);
    // COut1 (`0xb008..=0xb00c`) is always zero; emit 1-qword WREG_BULK.
    let cout1_hdr = g2cf_proto::qman::encode_wreg_bulk_header(
        g2cf_proto::qman::MME_ARCH_BASE_ADDR_COUT1,
        1,
        false,
        false,
        true,
    )
    .map_err(|_| PacketError::Address)?;
    program.extend_from_slice(&cout1_hdr);
    program.extend_from_slice(&desc[0..2]);
    // Emit COut0, A, B via WREG64 (if dynamic) or 1-qword WREG_BULK (if static).
    for (reg, addr) in addrs {
        super::dag::dynamic_bases::push_addr64(&mut program, reg, addr, Some(layout), false)?;
    }
    // Emit remaining 87 non-address qwords (`0xb028..=0xb2dc`) with SWTC=1.
    let tail_qwords = (MME_DESC_QWORDS - 4) as u32;
    let tail_reg = (MME_DESC_BASE + 32) as u16;
    let tail_hdr = g2cf_proto::qman::encode_wreg_bulk_header(tail_reg, tail_qwords, false, true, true)
        .map_err(|_| PacketError::Address)?;
    program.extend_from_slice(&tail_hdr);
    program.extend_from_slice(&desc[8..182]);
    check_program_length((program.len() * 4) as u32)?;
    Ok((program, true))
}

/// Like [`mme_program_after`], emitting `PACKET_WREG_64_SHORT` / `LONG` for
/// changed dynamic `{COut0, A, B}` base registers while preserving delta
/// compression for the remaining descriptor fields (`0xb028..=0xb2dc`).
pub(crate) fn mme_program_after_with_bases(
    prev: &[u32; 182],
    curr: &[u32; 182],
    bases: Option<&super::dag::DynamicBaseLayout>,
) -> Result<(Vec<u32>, bool)> {
    let Some(layout) = bases else {
        return Ok((mme_program_after(prev, curr)?, false));
    };
    validate_stock_mme_descriptor(prev)?;
    validate_stock_mme_descriptor(curr)?;
    let addr_pairs = [
        (g2cf_proto::qman::MME_ARCH_BASE_ADDR_COUT0, 2usize),
        (g2cf_proto::qman::MME_ARCH_BASE_ADDR_A, 4usize),
        (g2cf_proto::qman::MME_ARCH_BASE_ADDR_B, 6usize),
    ];
    let any_dynamic = addr_pairs.iter().any(|&(_, idx)| {
        let p = u64::from(prev[idx]) | (u64::from(prev[idx + 1]) << 32);
        let c = u64::from(curr[idx]) | (u64::from(curr[idx + 1]) << 32);
        layout.resolve_addr(p).is_some() || layout.resolve_addr(c).is_some()
    });
    if !any_dynamic {
        return Ok((mme_program_after(prev, curr)?, false));
    }

    // Collect changed address writes (for qwords 1..4) and non-address writes
    // (for qwords 4..91) using the same DP as mme_program_after.
    let mut addr_changes: Vec<(u16, u64)> = Vec::new();
    for (reg, idx) in addr_pairs {
        let p = u64::from(prev[idx]) | (u64::from(prev[idx + 1]) << 32);
        let c = u64::from(curr[idx]) | (u64::from(curr[idx + 1]) << 32);
        if p != c {
            addr_changes.push((reg, c));
        }
    }

    const TAIL_QWORDS: usize = MME_DESC_QWORDS - 4;
    let mut bulk_start = [None; TAIL_QWORDS];
    let mut best = (0usize, 0usize);
    let mut open = (usize::MAX, usize::MAX);
    let mut start = 0;
    for (q, choice) in bulk_start.iter_mut().enumerate() {
        let offset = 8 + q * 2;
        let changes = usize::from(prev[offset] != curr[offset])
            + usize::from(prev[offset + 1] != curr[offset + 1]);
        let header = (best.0 + 2, best.1 + 1);
        if header < open {
            start = q;
            open = header;
        }
        open.0 += 2;
        let singles = (best.0 + 2 * changes, best.1 + changes);
        if open < singles {
            *choice = Some(start);
            best = open;
        } else {
            best = singles;
        }
    }

    if addr_changes.is_empty() && best.0 == 0 {
        return Ok((QMAN_NOP_SWITCH.to_vec(), true));
    }

    let mut writes = Vec::with_capacity(best.1);
    let mut end = TAIL_QWORDS;
    while end > 0 {
        if let Some(first) = bulk_start[end - 1] {
            writes.push(8 + 2 * first..8 + 2 * end);
            end = first;
        } else {
            end -= 1;
            for i in (8 + 2 * end..8 + 2 * end + 2).rev() {
                if curr[i] != prev[i] {
                    writes.push(i..i + 1);
                }
            }
        }
    }

    let mut program = Vec::with_capacity(addr_changes.len() * 4 + best.0);
    let has_tail = !writes.is_empty();
    for (i, &(reg, addr)) in addr_changes.iter().enumerate() {
        let swtc = !has_tail && i + 1 == addr_changes.len();
        super::dag::dynamic_bases::push_addr64(&mut program, reg, addr, Some(layout), swtc)?;
    }
    while let Some(range) = writes.pop() {
        let reg_offset = MME_DESC_BASE + 4 * range.start as u32;
        let ctl = (1 << 31) | (u32::from(writes.is_empty()) << 30) | (reg_offset << 8);
        if range.len() == 1 {
            program.extend([curr[range.start], ctl | (1 << 24)]);
        } else {
            program.extend([(range.len() / 2) as u32, ctl | (2 << 24)]);
            program.extend_from_slice(&curr[range]);
        }
    }

    let (full, used_full) = mme_program_with_bases(curr, Some(layout))?;
    if program.len() >= full.len() {
        return Ok((full, used_full));
    }
    check_program_length((program.len() * 4) as u32)?;
    Ok((program, true))
}

/// Build a checked minimal static QMAN program (`WREG_32` / 8-byte-aligned
/// `WREG_BULK` / `NOP`) updating the architectural MME descriptor registers
/// (`0xb008..=0xb2dc`) from `prev` to `curr` within the same ordinary stock
/// work-descriptor list.
///
/// Tier B provenance:
/// - `specs/gaudi2/mme.h` and `mme_ctrl_lo_regs.h`: `CMD_COMMIT` (`0x03ff`)
///   copies the SW architectural register file (`0xb008..=0xb2dc`) into the
///   next 4-deep shadow slot without modifying the architectural registers.
/// - `gaudi2_packets.h`: `PACKET_WREG_32` (`opcode = 1`, 4-byte aligned,
///   `reg = 0`), `PACKET_WREG_BULK` (`opcode = 2`, 8-byte aligned,
///   `size64 >= 1`), `PACKET_NOP` (`opcode = 0x0a`), `MB = 1`, `EB = 0`,
///   `pred = 0`, and `SWTC = 1` on the final packet only.
/// - `synapse/src/platform/gaudi2/graph_compiler/command_queue.cpp`
///   (`forceStaticConfig`): emit one `NOP | MB | SWTC` when zero registers
///   differ so static/dynamic CQ switching stays identical.
/// - `firmware/g2cf-arc-mme/main.c` and `compact.h`: in an ordinary stock or
///   proved `COMPACT_PASSTHROUGH` list, `WD_FENCE_AND_EXE` unconditionally
///   writes `0xb14c` (word 81), `0xb154` (word 83), and `0xb004` (`CMD_COMMIT`).
///   Both `prev` and `curr` must have zero placeholders at words 81 and 83.
///
/// Never carry register state across list barriers (`ENG_CMD_BARRIER` clobbers
/// sync/AGU/SS registers); work descriptor 0 of every list must use full
/// [`mme_program`]. Falls back to full 736-byte [`mme_program`] if the delta
/// is not strictly shorter.
pub fn mme_program_after(prev: &[u32; 182], curr: &[u32; 182]) -> Result<Vec<u32>> {
    validate_stock_mme_descriptor(prev)?;
    validate_stock_mme_descriptor(curr)?;

    // Minimize (dwords, packets) lexicographically. At each aligned qword
    // either emit its isolated changes, or end a bulk packet here. Extending
    // any open bulk costs the same two words, so retain only the cheapest
    // open start. A gap can be cheaper to bridge than to split.
    let mut bulk_start = [None; MME_DESC_QWORDS];
    let mut best = (0usize, 0usize);
    let mut open = (usize::MAX, usize::MAX);
    let mut start = 0;
    for (q, choice) in bulk_start.iter_mut().enumerate() {
        let offset = q * 2;
        let changes = usize::from(prev[offset] != curr[offset])
            + usize::from(prev[offset + 1] != curr[offset + 1]);
        let header = (best.0 + 2, best.1 + 1);
        if header < open {
            start = q;
            open = header;
        }
        open.0 += 2;
        let singles = (best.0 + 2 * changes, best.1 + changes);
        if open < singles {
            *choice = Some(start);
            best = open;
        } else {
            best = singles;
        }
    }
    if best.0 == 0 {
        return Ok(QMAN_NOP_SWITCH.to_vec());
    }
    if best.0 >= 2 + curr.len() {
        return mme_program(curr);
    }

    // Reconstruct the contiguous word ranges from the final qword.
    // Two changes in a qword always favor a bulk over two single writes.
    let mut writes = Vec::with_capacity(best.1);
    let mut end = MME_DESC_QWORDS;
    while end > 0 {
        if let Some(first) = bulk_start[end - 1] {
            writes.push(2 * first..2 * end);
            end = first;
        } else {
            end -= 1;
            for i in (2 * end..2 * end + 2).rev() {
                if curr[i] != prev[i] {
                    writes.push(i..i + 1);
                }
            }
        }
    }
    let mut program = Vec::with_capacity(best.0);
    while let Some(range) = writes.pop() {
        let reg_offset = MME_DESC_BASE + 4 * range.start as u32;
        let ctl = (1 << 31) | (u32::from(writes.is_empty()) << 30) | (reg_offset << 8);
        if range.len() == 1 {
            program.extend([curr[range.start], ctl | (1 << 24)]);
        } else {
            program.extend([(range.len() / 2) as u32, ctl | (2 << 24)]);
            program.extend_from_slice(&curr[range]);
        }
    }
    if program.len() != best.0 {
        return Err(PacketError::Job);
    }
    check_program_length((program.len() * 4) as u32)?;
    Ok(program)
}

/// Independent MME activation. Pass the validated CMD_COMMIT or CMD_NULL.
/// Switch back to static after commit, increment the virtual signal by one.
pub const fn mme_context(commit: u32) -> [u32; 9] {
    [commit, 0x101, 0, 0, 0, 0, 0, 0, 0]
}

pub(super) fn check_program_length(bytes: u32) -> Result<()> {
    // STATIC_DESC length fits 13 bits and a whole number of qwords.
    if bytes == 0 || bytes >= 1 << 13 || !bytes.is_multiple_of(8) {
        return Err(PacketError::Length);
    }
    Ok(())
}

pub(super) fn finish_chunk(words: &mut Vec<u32>) {
    let pad = CHUNK_WORDS - words.len() % CHUNK_WORDS - 1;
    words.push(NOP | ((pad as u32) << 9));
    words.resize(words.len() + pad, 0);
}

pub(super) fn lists(program_bytes: u32, wd: Option<Group>, per_engine: bool) -> Result<Vec<u32>> {
    ranked_lists(program_bytes, wd, if per_engine { 2 } else { 1 })
}

pub(super) fn ranked_lists(
    program_bytes: u32,
    wd: Option<Group>,
    count: usize,
) -> Result<Vec<u32>> {
    check_program_length(program_bytes)?;
    if !matches!(count, 1 | 2 | 5) || (count == 5 && wd.is_some()) || wd == Some(Group::Edma) {
        return Err(PacketError::Job);
    }
    let mut out = Vec::with_capacity((1 + count) * CHUNK_WORDS);
    // Begin on dynamic and hand off to the static program before the WD.
    // LIST_SIZE includes all padding. Set topology_start on both independent lists.
    out.extend([LIST_START, NOP | SWITCH]);
    if let Some(group) = wd {
        // Base 2, context 0 at offset 0. Wait for exactly one DMA.
        out.extend([
            3 | YIELD | (2 << 5) | (group.context_bytes() << 8),
            0,
            2 | YIELD | (1 << 5),
        ]);
    }
    finish_chunk(&mut out);
    for i in 0..count {
        // For WD programs SWTC in QMAN transfers control to the dynamic
        // commit, whose switch then returns to this final static NOP.
        // With no WD the program has no SWTC and goes straight to this NOP.
        let desc = 5 | (ALL << 8) | (program_bytes << 16) | (1 << 29);
        out.extend([
            LIST_START,
            desc | if wd.is_some() { YIELD } else { 0 },
            (i as u32) * program_bytes,
            NOP | SWITCH,
        ]);
        finish_chunk(&mut out);
    }
    Ok(out)
}

/// Dynamic and static ECB for a broadcast program with no WD or inline SWTC.
pub fn static_ecb(program_bytes: u32) -> Result<Vec<u32>> {
    lists(program_bytes, None, false)
}

/// One MME WD, shared context, one broadcast or two adjacent programs.
/// Each program ends with SWTC. The two-program form uses a 256-byte
/// engine stride in DISPATCH_COMPUTE_ECB_LIST_V3.
pub fn mme_ecb(program_bytes: u32, per_engine: bool) -> Result<Vec<u32>> {
    lists(program_bytes, Some(Group::Mme), per_engine)
}

/// One broadcast program ending with SWTC and a shared TPC WD context.
pub fn tpc_ecb(program_bytes: u32) -> Result<Vec<u32>> {
    lists(program_bytes, Some(Group::Tpc), false)
}

/// Two WDs on each MME, with separate DMA destinations and matching
/// per-engine static chunks. Programs are [engine][activation][word].
pub(super) fn mme_pair_ecb_sized(sizes: [u32; 2], combined: bool) -> Vec<u32> {
    let mut out = Vec::with_capacity(3 * CHUNK_WORDS);
    out.extend([LIST_START, NOP | SWITCH]);
    let bytes = Group::Mme.context_bytes();
    if combined {
        // Same 72-byte SCHED_DMA as a two-part reduction. Both adjacent
        // slots arrive together. WD 0 consumes the sole DMA completion.
        // WD 1 still applies the virtual TPC wait from context slot 1.
        out.extend([
            3 | YIELD | (2 << 5) | ((2 * bytes) << 8),
            0,
            2 | YIELD | (1 << 5),
            2 | YIELD | (1 << 11),
        ]);
    } else {
        for id in 0..2 {
            let offset = id * bytes;
            // SCHED_DMA to context slot id, from the same offset at base 2.
            out.extend([3 | YIELD | (2 << 5) | (bytes << 8) | (offset << 18), offset]);
        }
        for id in 0..2 {
            // WD_FENCE_AND_EXE waits for its own DMA and returns to static.
            out.push(2 | YIELD | (1 << 5) | (id << 11));
        }
    }
    finish_chunk(&mut out);
    let mut offset = 0;
    for _ in 0..2 {
        out.push(LIST_START);
        for bytes in sizes {
            out.extend([5 | YIELD | (ALL << 8) | (bytes << 16) | (1 << 29), offset]);
            offset += bytes;
        }
        out.push(NOP | SWITCH);
        finish_chunk(&mut out);
    }
    out
}
