/* SPDX-License-Identifier: Apache-2.0 OR MIT
 *
 * Optional G2P1 multi-profile retained DCCM Compact table and checked fast
 * selector ABI for Gaudi 2 Stage 5 MME Engine ARC firmware (eng_g2cf_mme.bin).
 *
 * Preserves the frozen 128-byte G2M1 control block (0x80002400) and optional
 * 64-byte G2R1 report port (0x80002480) unchanged. All fields are little-endian.
 * Drain all compute before each operation. Serialize G2M1, G2R1 and G2P1
 * across both ARCs. Verify both acknowledgements before issuing more work.
 * With RESET_ON_ALLOC_BARRIER alone, SELECT requires a zero live cursor.
 * Use no reset or RESET_ON_DISPATCH_ECB for arbitrary switches. Before each
 * unreset replay ensure the complete table fits before the 32-bit wrap.
 * Safe to include from both C11 and ARCv2 assembly (__ASSEMBLER__).
 */
#ifndef G2CF_MME_PROFILE_ABI_H
#define G2CF_MME_PROFILE_ABI_H

#include "g2cf_mme_report_abi.h"

/* Extra capability bit in G2M1 ctrl.caps on BOTH ARC 31 and ARC 32 */
#define G2CF_MME_CAP_PROFILES            0x400u       /* (1u << 10) */

#define G2CF_MME_PROFILE_MAGIC           0x31503247u  /* "G2P1" */
#define G2CF_MME_PROFILE_ABI             1u
#define G2CF_MME_PROFILE_DCCM_OFF        0x24C0u
#define G2CF_MME_PROFILE_ARC_ADDR        (G2CF_MME_DCCM_BASE + G2CF_MME_PROFILE_DCCM_OFF)
#define G2CF_MME_PROFILE_PORT_BYTES      64u

/* Retained DCCM profile table limits */
#define G2CF_MME_PROFILE_SLOTS           16u          /* slot IDs 0..15 */
#define G2CF_MME_PROFILE_MAX_RUNS        G2CF_MME_COMPACT_MAX_RUNS  /* 512 total */

/* Command/ack word bit layout (cmd at +0x08, ack at +0x0c) */
#define G2CF_MME_PROFILE_SEQ_MASK        0x00FFFFFFu  /* [23:0] seq: 1..0xFFFFFF */
#define G2CF_MME_PROFILE_MAX_SEQ         0x00FFFFFFu
#define G2CF_MME_PROFILE_SLOT_SHIFT      24u          /* [27:24] slot: 0..15 */
#define G2CF_MME_PROFILE_SLOT_MASK       0xFu
#define G2CF_MME_PROFILE_OP_SHIFT        28u          /* [30:28] op: 1..5 */
#define G2CF_MME_PROFILE_OP_MASK         0x7u
#define G2CF_MME_PROFILE_ERROR           0x80000000u  /* [31] 0 on cmd, 1 on refused ack */

/* Profile port opcodes (cmd[30:28]) */
#define G2CF_MME_PROFILE_OP_SELECT       1u  /* activate installed slot */
#define G2CF_MME_PROFILE_OP_DESELECT     2u  /* return to mode 0, retaining installed slots */
#define G2CF_MME_PROFILE_OP_INSTALL      3u  /* idle-only explicit provision into empty slot */
#define G2CF_MME_PROFILE_OP_EVICT        4u  /* idle-only explicit eviction of non-active slot */
#define G2CF_MME_PROFILE_OP_EVICT_ALL    5u  /* idle-only explicit eviction of all slots */

/* state_info (+0x14) bit layout */
#define G2CF_MME_PROFILE_ST_MASK_BITS    0x0000FFFFu  /* [15:0] installed_mask */
#define G2CF_MME_PROFILE_ST_ACTIVE_SHIFT 16u          /* [19:16] active_slot (0 if inactive) */
#define G2CF_MME_PROFILE_ST_ACTIVE_MASK  0xFu
#define G2CF_MME_PROFILE_ST_VALID_BIT    (1u << 20)   /* [20] 1 if a profile is active */
#define G2CF_MME_PROFILE_ST_RUNS_SHIFT   21u          /* [30:21] used_runs (0..512) */
#define G2CF_MME_PROFILE_ST_RUNS_MASK    0x3FFu

/* run_range (+0x28) bit layout */
#define G2CF_MME_PROFILE_FIRST_MASK      0xFFFFu      /* [15:0] first_run (0..511) */
#define G2CF_MME_PROFILE_COUNT_SHIFT     16u          /* [31:16] run_count (1..512) */

/* Byte offsets into struct g2cf_mme_profile_port_v1 */
#define G2CF_MME_PROFILE_O_MAGIC         0x00u
#define G2CF_MME_PROFILE_O_ABI           0x04u
#define G2CF_MME_PROFILE_O_CMD           0x08u
#define G2CF_MME_PROFILE_O_ACK           0x0Cu
#define G2CF_MME_PROFILE_O_STATUS        0x10u
#define G2CF_MME_PROFILE_O_STATE_INFO    0x14u
#define G2CF_MME_PROFILE_O_EXPECTED_WD   0x18u
#define G2CF_MME_PROFILE_O_FLAGS         0x1Cu
#define G2CF_MME_PROFILE_O_TABLE_LO      0x20u
#define G2CF_MME_PROFILE_O_TABLE_HI      0x24u
#define G2CF_MME_PROFILE_O_RUN_RANGE     0x28u
#define G2CF_MME_PROFILE_O_ROUTER_OFF    0x2Cu
#define G2CF_MME_PROFILE_O_ROUTER_CNT    0x30u
#define G2CF_MME_PROFILE_O_SYNC_SOB      0x34u
#define G2CF_MME_PROFILE_O_RESERVED      0x38u

#ifndef __ASSEMBLER__
#include <stddef.h>
#include <stdint.h>

/* 64-byte DCCM profile port at 0x800024c0 (immediately after G2R1 at 0x80002480).
 *
 * Strictly idle-only protocol (Q0 empty, ARC CQ & CQ4 drained, no pending G2M1
 * or G2R1 handshake, state == RUN, fault_code == 0):
 * - Host writes expected_wd_seq (plus INSTALL fields for OP_INSTALL) and keeps
 *   reserved[0..1] == 0, executes a write fence, then publishes cmd LAST.
 * - Firmware validates all preconditions and writes status/state_info (and
 *   mirrors active config into G2M1 ctrl on SELECT/DESELECT), then writes ack LAST.
 * - On hot-path OP_SELECT / OP_DESELECT: 2 posted writes + 1 read per ARC.
 * - Any refusal sets bit 31 of ack, latches status & G2M1 fault_code, restores
 *   safe mode 0 + default HBM2 window, and closes G2P1 while keeping G2M1 mode 0
 *   teardown alive.
 */
struct g2cf_mme_profile_port_v1 {
    uint32_t magic;              /* 0x00 FW: G2CF_MME_PROFILE_MAGIC ("G2P1") */
    uint32_t abi_version;        /* 0x04 FW: G2CF_MME_PROFILE_ABI (1) */
    uint32_t cmd;                /* 0x08 Host (publish last): op | slot | seq */
    uint32_t ack;                /* 0x0c FW (publish last): cmd (ok) or cmd|ERROR */
    uint32_t status;             /* 0x10 FW: 0 on OK, G2CF_MME_FAULT_* on refusal */
    uint32_t state_info;         /* 0x14 FW: installed_mask | active | used_runs */
    uint32_t expected_wd_seq;    /* 0x18 Host (all ops): must equal live wd_seq */
    uint32_t flags;              /* 0x1c Host (INSTALL): Compact Mode 3 flags */
    uint32_t table_hbm_addr_lo;  /* 0x20 Host (INSTALL): 64B-aligned HBM VA lo32 */
    uint32_t table_hbm_addr_hi;  /* 0x24 Host (INSTALL): user HBM VA hi32 */
    uint32_t run_range;          /* 0x28 Host (INSTALL): first_run | (run_count<<16) */
    uint32_t router_hbm_off;     /* 0x2c Host (INSTALL): 4B-aligned HBM2 window off */
    uint32_t router_entries;     /* 0x30 Host (INSTALL): 1..65536 */
    uint32_t sync_sob_lbu_addr;  /* 0x34 Host (INSTALL): 0 or DCORE0..3 SM SOB LBU */
    uint32_t reserved[2];        /* 0x38..0x3f Host: must be 0 on every op */
};

static inline uint32_t g2cf_mme_profile_cmd(uint32_t op, uint32_t slot, uint32_t seq)
{
    return ((op & G2CF_MME_PROFILE_OP_MASK) << G2CF_MME_PROFILE_OP_SHIFT)
         | ((slot & G2CF_MME_PROFILE_SLOT_MASK) << G2CF_MME_PROFILE_SLOT_SHIFT)
         | (seq & G2CF_MME_PROFILE_SEQ_MASK);
}

static inline uint32_t g2cf_mme_profile_run_range(uint32_t first_run, uint32_t run_count)
{
    return (first_run & G2CF_MME_PROFILE_FIRST_MASK)
         | ((run_count & 0xFFFFu) << G2CF_MME_PROFILE_COUNT_SHIFT);
}

static inline uint32_t g2cf_mme_profile_state_info(uint32_t installed_mask,
                                                   uint32_t active_slot,
                                                   uint32_t active_valid,
                                                   uint32_t used_runs)
{
    return (installed_mask & G2CF_MME_PROFILE_ST_MASK_BITS)
         | (active_valid
                ? (((active_slot & G2CF_MME_PROFILE_ST_ACTIVE_MASK)
                    << G2CF_MME_PROFILE_ST_ACTIVE_SHIFT)
                   | G2CF_MME_PROFILE_ST_VALID_BIT)
                : 0u)
         | ((used_runs & G2CF_MME_PROFILE_ST_RUNS_MASK) << G2CF_MME_PROFILE_ST_RUNS_SHIFT);
}

#define G2CF_PROF_ASSERT(field, off) \
    _Static_assert(offsetof(struct g2cf_mme_profile_port_v1, field) == (off), #field " offset")
G2CF_PROF_ASSERT(magic,             G2CF_MME_PROFILE_O_MAGIC);
G2CF_PROF_ASSERT(abi_version,       G2CF_MME_PROFILE_O_ABI);
G2CF_PROF_ASSERT(cmd,               G2CF_MME_PROFILE_O_CMD);
G2CF_PROF_ASSERT(ack,               G2CF_MME_PROFILE_O_ACK);
G2CF_PROF_ASSERT(status,            G2CF_MME_PROFILE_O_STATUS);
G2CF_PROF_ASSERT(state_info,        G2CF_MME_PROFILE_O_STATE_INFO);
G2CF_PROF_ASSERT(expected_wd_seq,   G2CF_MME_PROFILE_O_EXPECTED_WD);
G2CF_PROF_ASSERT(flags,             G2CF_MME_PROFILE_O_FLAGS);
G2CF_PROF_ASSERT(table_hbm_addr_lo, G2CF_MME_PROFILE_O_TABLE_LO);
G2CF_PROF_ASSERT(table_hbm_addr_hi, G2CF_MME_PROFILE_O_TABLE_HI);
G2CF_PROF_ASSERT(run_range,         G2CF_MME_PROFILE_O_RUN_RANGE);
G2CF_PROF_ASSERT(router_hbm_off,    G2CF_MME_PROFILE_O_ROUTER_OFF);
G2CF_PROF_ASSERT(router_entries,    G2CF_MME_PROFILE_O_ROUTER_CNT);
G2CF_PROF_ASSERT(sync_sob_lbu_addr, G2CF_MME_PROFILE_O_SYNC_SOB);
G2CF_PROF_ASSERT(reserved,          G2CF_MME_PROFILE_O_RESERVED);
#undef G2CF_PROF_ASSERT

_Static_assert(sizeof(struct g2cf_mme_profile_port_v1) == G2CF_MME_PROFILE_PORT_BYTES,
               "profile port size");
_Static_assert(G2CF_MME_REPORT_DCCM_OFF + G2CF_MME_REPORT_PORT_BYTES == G2CF_MME_PROFILE_DCCM_OFF,
               "profile port placement");

#endif /* !__ASSEMBLER__ */
#endif /* G2CF_MME_PROFILE_ABI_H */
