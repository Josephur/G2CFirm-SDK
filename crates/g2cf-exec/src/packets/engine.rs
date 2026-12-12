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
/// `op = 1`, Tier B `gaudi2_packets.h`). Captures a 64-bit timestamp
/// (measured 50 MHz domain) and writes it little-endian to `addr`.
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

/// Build a single WREG_BULK for an absolute-address MME descriptor from
/// g2cf-mme-desc. Addresses are checked here, matrix geometry and ownership
/// must already have been validated. The ARC supplies sync addresses and
/// commit. The status and command words at 0xb000 and 0xb004 stay untouched.
pub fn mme_program(desc: &[u32; 182]) -> Result<Vec<u32>> {
    // COut1 is unused. COut0, A and B must be populated before submission.
    if desc[0..2] != [0, 0] {
        return Err(PacketError::Address);
    }
    for pair in desc[2..8].chunks_exact(2) {
        if !device_span(u64::from(pair[0]) | (u64::from(pair[1]) << 32), 1) {
            return Err(PacketError::Address);
        }
    }
    let mut program = Vec::with_capacity(184);
    // Size in qwords. MB=1, SWTC=1, EB=0, predicate=0.
    program.extend([91, (1 << 31) | (1 << 30) | (2 << 24) | (0xb008 << 8)]);
    program.extend_from_slice(desc);
    Ok(program)
}

/// Independent MME activation. Pass the validated CMD_COMMIT or CMD_NULL.
/// Switch back to static after commit, increment the virtual signal by one.
pub const fn mme_context(commit: u32) -> [u32; 9] {
    [commit, 0x101, 0, 0, 0, 0, 0, 0, 0]
}

pub(super) fn check_program_length(bytes: u32) -> Result<()> {
    // TODO(rusty-bends-overhaul): STATIC_DESC length fits 13 bits and a whole number of qwords.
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
    check_program_length(program_bytes)?;
    let count = if per_engine { 2 } else { 1 };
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
pub(super) fn mme_pair_ecb() -> Vec<u32> {
    let mut out = Vec::with_capacity(3 * CHUNK_WORDS);
    out.extend([LIST_START, NOP | SWITCH]);
    let bytes = Group::Mme.context_bytes();
    for id in 0..2 {
        let offset = id * bytes;
        // SCHED_DMA to context slot id, from the same offset at base 2.
        out.extend([3 | YIELD | (2 << 5) | (bytes << 8) | (offset << 18), offset]);
    }
    for id in 0..2 {
        // WD_FENCE_AND_EXE waits for its own DMA and returns to static.
        out.push(2 | YIELD | (1 << 5) | (id << 11));
    }
    finish_chunk(&mut out);
    for engine in 0..2 {
        out.push(LIST_START);
        for activation in 0..2 {
            const BYTES: u32 = 736;
            out.extend([
                5 | YIELD | (ALL << 8) | (BYTES << 16) | (1 << 29),
                (2 * engine + activation) * BYTES,
            ]);
        }
        out.push(NOP | SWITCH);
        finish_chunk(&mut out);
    }
    out
}
