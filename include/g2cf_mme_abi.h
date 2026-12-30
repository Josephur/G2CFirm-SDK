/* SPDX-License-Identifier: Apache-2.0 OR MIT
 *
 * G2CF_MME_INDIRECT_V1 frozen ABI contract for Gaudi 2 Stage 5 MME Engine ARC
 * firmware (eng_g2cf_mme.bin). Shared single source of truth with crates/g2cf-proto.
 *
 * Safe to include from both C11 and ARCv2 assembly (__ASSEMBLER__).
 */
#ifndef G2CF_MME_ABI_H
#define G2CF_MME_ABI_H

/* DCCM control block location (inside proven-free 0x800020f0..0x80007fff) */
#define G2CF_MME_DCCM_BASE             0x80000000u
#define G2CF_MME_CTRL_DCCM_OFF         0x2400u
#define G2CF_MME_CTRL_ARC_ADDR         (G2CF_MME_DCCM_BASE + G2CF_MME_CTRL_DCCM_OFF)

#define G2CF_MME_MAGIC                 0x314D3247u  /* "G2M1", published last at boot */
#define G2CF_MME_ABI_VERSION           1u

/* Accepted Gaudi 2 MME Compute ARC IDs */
#define G2CF_MME_ARC_NUM_DCORE0        31u          /* 0x1f: DCORE0_MME_0, engine_index=0 */
#define G2CF_MME_ARC_NUM_DCORE2        32u          /* 0x20: DCORE2_MME_0, engine_index=1 */

/* User HBM VA validation and ARC_REGION6_HBM2 window bounds */
#define G2CF_MME_HBM_HI_MASK           0xFFFFFF00u
#define G2CF_MME_HBM_HI_PREFIX         0x10016000u
#define G2CF_MME_HBM_WIN_SIZE          0x10000000u  /* 256 MiB */
#define G2CF_MME_HBM_WIN_BASE          0x60000000u  /* ARC_REGION6_HBM2 */
/* Tier B gaudi2.h SRAM_BASE_ADDR / SRAM_SIZE. Device fabric addresses,
 * distinct from the ARC-local alias. The exclusive end is a 4 GiB boundary. */
#define G2CF_MME_SRAM_HI               0x1000FFFFu
#define G2CF_MME_SRAM_LO               0xFD000000u
#define G2CF_MME_SRAM_BYTES            0x03000000u
#define G2CF_MME_TABLE_ALIGN           32u
#define G2CF_MME_MAX_TABLE_ENTRIES     65536u
#define G2CF_MME_MAX_ROUTER_ENTRIES    65536u
#define G2CF_MME_ROUTER_SKIP_SENTINEL  0xFFFFu

/* Valid DCORE0..3 Sync Manager SOB LBU address ranges (4-byte aligned) */
#define G2CF_MME_SM0_SOB_LBU_START     0xF4100000u
#define G2CF_MME_SM0_SOB_LBU_END       0xF4107FFCu
#define G2CF_MME_SM1_SOB_LBU_START     0xF4300000u
#define G2CF_MME_SM1_SOB_LBU_END       0xF4307FFCu
#define G2CF_MME_SM2_SOB_LBU_START     0xF4500000u
#define G2CF_MME_SM2_SOB_LBU_END       0xF4507FFCu
#define G2CF_MME_SM3_SOB_LBU_START     0xF4700000u
#define G2CF_MME_SM3_SOB_LBU_END       0xF4707FFCu

/* Capability bitmask (ctrl.caps) */
#define G2CF_MME_CAP_PASSTHROUGH       (1u << 0)
#define G2CF_MME_CAP_INDIRECT_V1       (1u << 1)
#define G2CF_MME_CAP_COND_SKIP         (1u << 2)
#define G2CF_MME_CAP_FP8_BIAS          (1u << 3)
#define G2CF_MME_CAP_ROUTER_IDX        (1u << 4)
#define G2CF_MME_CAP_ROUTER_SYNC       (1u << 5)
#define G2CF_MME_CAP_WAIT_VIRT_TPC_SOB (1u << 6)
#define G2CF_MME_CAP_INDIRECT_V2       (1u << 7)
#define G2CF_MME_CAP_COMPACT_BUCKETS   (1u << 8)
/* Bits 9 and 10 belong to G2R1 and G2P1. These extensions apply only
 * to Compact B and explicitly pitched Compact runs, respectively. */
#define G2CF_MME_CAP_COMPACT_SRAM_B    (1u << 11)
#define G2CF_MME_CAP_COMPACT_PITCHES   (1u << 12)
/* G2CF_MME_FLAG_COMPACT_EARLY_END is accepted. */
#define G2CF_MME_CAP_COMPACT_EARLY_END (1u << 13)
/* Pitched Compact runs take max_rows up to 128 instead of 64. */
#define G2CF_MME_CAP_COMPACT_ROWS_128  (1u << 14)
#define G2CF_MME_CAP_V2                (G2CF_MME_CAP_PASSTHROUGH | \
                                        G2CF_MME_CAP_INDIRECT_V1 | \
                                        G2CF_MME_CAP_COND_SKIP   | \
                                        G2CF_MME_CAP_FP8_BIAS    | \
                                        G2CF_MME_CAP_ROUTER_IDX  | \
                                        G2CF_MME_CAP_ROUTER_SYNC | \
                                        G2CF_MME_CAP_WAIT_VIRT_TPC_SOB | \
                                        G2CF_MME_CAP_INDIRECT_V2)
#define G2CF_MME_CAP_ALL               (G2CF_MME_CAP_V2 | G2CF_MME_CAP_COMPACT_BUCKETS)

/* Operating modes (ctrl.mode) */
#define G2CF_MME_MODE_PASSTHROUGH      0u
#define G2CF_MME_MODE_INDEXED          1u
#define G2CF_MME_MODE_ROUTED           2u
#define G2CF_MME_MODE_BUCKET_V2        3u

/* G2CF_MME_INDIRECT_V2 uses the frozen V1 control envelope. */
#define G2CF_MME_V2_FP8                1u /* expert flags, BF16 output in both cases */
#define G2CF_MME_V2_DENSE_BIAS         1u /* slot flags */
#define G2CF_MME_V2_PASSTHROUGH        2u
#define G2CF_MME_V2_MAX_ROWS           2048u
#define G2CF_MME_V2_MAX_DIM            65536u

/* Mode 3 compact layout v1. The run table is immutable through both
 * acknowledgements. The route words may be published separately by TPC. */
#define G2CF_MME_COMPACT_MAX_RUNS      512u
#define G2CF_MME_COMPACT_RUN_BYTES     64u
#define G2CF_MME_COMPACT_SLOT_BYTES    4u
#define G2CF_MME_COMPACT_FP8           1u
#define G2CF_MME_COMPACT_PASSTHROUGH   2u
#define G2CF_MME_COMPACT_PITCHED       4u
#define G2CF_MME_COMPACT_TRANS_B       8u /* only with PITCHED + FP8 */
#define G2CF_MME_COMPACT_ROWS_SHIFT    16u
#define G2CF_MME_COMPACT_ID_MASK       0xFFFFu

/* Control flags (ctrl.flags) */
#define G2CF_MME_FLAG_RESET_ON_ALLOC_BARRIER (1u << 0)
#define G2CF_MME_FLAG_RESET_ON_DISPATCH_ECB  (1u << 1)
#define G2CF_MME_FLAG_INV_DCACHE_PER_ENTRY   (1u << 2)
#define G2CF_MME_FLAG_ROUTER_SYNC_SOB        (1u << 3)
#define G2CF_MME_FLAG_WAIT_VIRT_TPC_SOB      (1u << 4)
#define G2CF_MME_FLAG_COMPACT_BUCKETS        (1u << 8) /* mode 3 only */
/* Only with COMPACT_BUCKETS and G2CF_MME_CAP_COMPACT_EARLY_END. The host
 * guarantees that a work descriptor whose context has no virtual wait has
 * its route word published before the previous descriptor of the same list
 * runs, that every completion of a routed template adds one, and that a
 * 24-byte static program inside a routed run only rebinds operands.
 * Trailing empty slots may then complete together. Their SOB reaches the
 * same value and every counter advances as if each slot ran. */
#define G2CF_MME_FLAG_COMPACT_EARLY_END      (1u << 9)

/* Firmware lifecycle state (ctrl.state) */
#define G2CF_MME_STATE_BOOT            0u
#define G2CF_MME_STATE_RUN             1u
#define G2CF_MME_STATE_FAULT           0xFA17u

/* Fault / refusal codes (ctrl.fault_code and ctrl.ack_status) */
#define G2CF_MME_FAULT_NONE            0u
#define G2CF_MME_FAULT_BAD_ARC_NUM     1u
#define G2CF_MME_FAULT_BAD_HS_ADDR     2u
#define G2CF_MME_FAULT_BAD_HBM_PREFIX  3u
#define G2CF_MME_FAULT_TABLE_OOB       4u
#define G2CF_MME_FAULT_WIN_MISMATCH    5u
#define G2CF_MME_FAULT_BAD_MODE        6u
#define G2CF_MME_FAULT_BAD_ENTRY_ADDR  7u
#define G2CF_MME_FAULT_BAD_SYNC_ADDR   8u
#define G2CF_MME_FAULT_BAD_BUCKET      9u
#define G2CF_MME_FAULT_BAD_BIAS        10u
#define G2CF_MME_FAULT_EXCEPTION       0xFA17u

/* Entry flags (entry.flags) */
#define G2CF_ENTRY_PASSTHROUGH         0u
#define G2CF_ENTRY_PATCH_ADDR          (1u << 0)
#define G2CF_ENTRY_PATCH_FP8_BIAS      (1u << 1)
#define G2CF_ENTRY_SKIP_NULL_DESC      (1u << 2)
#define G2CF_ENTRY_PER_ENGINE_ADDR     (1u << 3)
#define G2CF_ENTRY_WAIT_ROUTER_SOB     (1u << 4)

/* Operand selectors (entry.operand_sel) */
#define G2CF_OPERAND_A                 0u  /* 0xb018 ARCH_BASE_ADDR_A_LOW/HIGH */
#define G2CF_OPERAND_B                 1u  /* 0xb020 ARCH_BASE_ADDR_B_LOW/HIGH */
#define G2CF_OPERAND_COUT0             2u  /* 0xb010 ARCH_BASE_ADDR_COUT0_LOW/HIGH */

/* Byte offsets into struct g2cf_mme_ctrl_v1 (for assembly _trap & checks) */
#define G2CF_CTRL_O_MAGIC              0x00
#define G2CF_CTRL_O_ABI_VERSION        0x04
#define G2CF_CTRL_O_CAPS               0x08
#define G2CF_CTRL_O_STATE              0x0c
#define G2CF_CTRL_O_HEARTBEAT          0x10
#define G2CF_CTRL_O_ARC_NUM            0x14
#define G2CF_CTRL_O_ENGINE_INDEX       0x18
#define G2CF_CTRL_O_FAULT_CODE         0x1c
#define G2CF_CTRL_O_CFG_SEQ            0x20
#define G2CF_CTRL_O_MODE               0x24
#define G2CF_CTRL_O_FLAGS              0x28
#define G2CF_CTRL_O_TABLE_LO           0x2c
#define G2CF_CTRL_O_TABLE_HI           0x30
#define G2CF_CTRL_O_TABLE_ENTRIES      0x34
#define G2CF_CTRL_O_ROUTER_OFF         0x38
#define G2CF_CTRL_O_ROUTER_ENTRIES     0x3c
#define G2CF_CTRL_O_WD_SEQ_START       0x40
#define G2CF_CTRL_O_WD_SEQ_END         0x44
#define G2CF_CTRL_O_ACK_SEQ            0x48
#define G2CF_CTRL_O_ACK_STATUS         0x4c
#define G2CF_CTRL_O_WD_SEQ             0x50
#define G2CF_CTRL_O_PATCHED_COUNT      0x54
#define G2CF_CTRL_O_SKIPPED_COUNT      0x58
#define G2CF_CTRL_O_PASSTHROUGH_COUNT  0x5c
#define G2CF_CTRL_O_WIN_MSB            0x60
#define G2CF_CTRL_O_WIN_LSB            0x64
#define G2CF_CTRL_O_WIN_OFS            0x68
#define G2CF_CTRL_O_SYNC_SOB_LBU_ADDR  0x6c
#define G2CF_CTRL_O_F_ECR              0x70
#define G2CF_CTRL_O_F_ERET             0x74
#define G2CF_CTRL_O_F_EFA              0x78
#define G2CF_CTRL_O_F_ERSTATUS         0x7c

#ifndef __ASSEMBLER__
#include <stddef.h>
#include <stdint.h>

struct g2cf_mme_ctrl_v1 {
    /* 0x00..0x1f: Identity & lifecycle */
    uint32_t magic;              /* 0x00 G2CF_MME_MAGIC ("G2M1") */
    uint32_t abi_version;        /* 0x04 G2CF_MME_ABI_VERSION (1) */
    uint32_t caps;               /* 0x08 G2CF_MME_CAP_* bitmask */
    uint32_t state;              /* 0x0c G2CF_MME_STATE_* */
    uint32_t heartbeat;          /* 0x10 mirrors engine_arc_reg_t.heartbeat */
    uint32_t arc_num;            /* 0x14 31 (DCORE0) or 32 (DCORE2) */
    uint32_t engine_index;       /* 0x18 0 or 1 */
    uint32_t fault_code;         /* 0x1c G2CF_MME_FAULT_* */

    /* 0x20..0x47: Host-written configuration (publish cfg_seq last) */
    uint32_t cfg_seq;            /* 0x20 host increments after writing 0x24..0x47 & 0x6c */
    uint32_t mode;               /* 0x24 G2CF_MME_MODE_* */
    uint32_t flags;              /* 0x28 G2CF_MME_FLAG_* */
    uint32_t table_hbm_addr_lo;  /* 0x2c HBM VA low32, V1 aligned to 32 B, V2 to 64 B */
    uint32_t table_hbm_addr_hi;  /* 0x30 HBM VA high32 ((hi & 0xFFFFFF00) == 0x10016000) */
    uint32_t table_entries;      /* 0x34 1..512 compact runs, otherwise 1..65536 */
    uint32_t router_hbm_off;     /* 0x38 same window, V1/compact/V2 aligned to 2/4/32 B */
    uint32_t router_entries;     /* 0x3c 0 if indexed, 1..65536 if routed or V2 */
    uint32_t wd_seq_start;       /* 0x40 first WD_FENCE_AND_EXE index to intercept */
    uint32_t wd_seq_end;         /* 0x44 exclusive end index (0 = unbounded) */

    /* 0x48..0x6f: Firmware telemetry, ack, window readback, router sync SOB */
    uint32_t ack_seq;            /* 0x48 equals cfg_seq once applied or refused */
    uint32_t ack_status;         /* 0x4c 0=OK or G2CF_MME_FAULT_* */
    uint32_t wd_seq;             /* 0x50 current WD_FENCE_AND_EXE invocation counter */
    uint32_t patched_count;      /* 0x54 MME activations patched */
    uint32_t skipped_count;      /* 0x58 MME activations skipped via NULL_DESC */
    uint32_t passthrough_count;  /* 0x5c unmodified pass-through MME activations */
    uint32_t win_msb;            /* 0x60 AUX_HBM2_MSB_ADDR readback */
    uint32_t win_lsb;            /* 0x64 AUX_HBM2_LSB_ADDR readback */
    uint32_t win_ofs;            /* 0x68 AUX_HBM2_OFFSET readback */
    uint32_t sync_sob_lbu_addr;  /* 0x6c host-written DCORE0..3 SM SOB LBU addr (or 0) */

    /* 0x70..0x7f: Fault diagnostics populated by _trap before halt */
    uint32_t f_ecr;              /* 0x70 */
    uint32_t f_eret;             /* 0x74 */
    uint32_t f_efa;              /* 0x78 */
    uint32_t f_erstatus;         /* 0x7c */
};

struct g2cf_mme_entry_v1 {
    uint32_t flags;              /* 0x00 G2CF_ENTRY_* */
    uint32_t operand_sel;        /* 0x04 G2CF_OPERAND_{A,B,COUT0} */
    uint64_t addr_eng0;          /* 0x08 64-bit HBM VA for DCORE0_MME_0 (or shared) */
    uint64_t addr_eng1;          /* 0x10 64-bit HBM VA for DCORE2_MME_0 (PER_ENGINE_ADDR) */
    uint32_t fp8_bias;           /* 0x18 value for 0xb298 when PATCH_FP8_BIAS set */
    uint32_t sync_target;        /* 0x1c target SOB value when WAIT_ROUTER_SOB set */
};

/* V2 table_hbm_addr is 64-byte aligned. Unit-stride inner dimensions
 * A[M,K], B[K,N], C[M,N]. Capacity bounds A and C allocations in rows. */
struct g2cf_mme_expert_v2 {
    uint64_t a[2], b[2], c[2]; /* per engine, including static base offsets */
    uint32_t k, n, capacity, flags;
};

/* V2 router_hbm_off selects a 32-byte aligned array of these records.
 * Zero rows in a bucket request NULL_DESC. Other modes are explicit. */
struct g2cf_mme_slot_v2 {
    uint32_t expert_id, a_row_off, c_row_off, m_rows;
    uint32_t fp8_bias, flags, reserved[2];
};

/* One consecutive run of static templates. end is the exclusive slot
 * index. B[id] = b[engine] + id * stride_bytes. The audited descriptor
 * supplies A and C for up to max_rows rows. A passthrough run sets only
 * end and flags. With CAP_COMPACT_PITCHES and COMPACT_PITCHED only,
 * reserved[0..2] hold lda, ldb and ldc in elements. All unused words
 * including reserved[3] must be zero. COMPACT_TRANS_B selects Nk storage. */
struct g2cf_mme_compact_run {
    uint64_t b[2];
    uint32_t end, count, stride_bytes, k, n, max_rows, flags, fp8_bias;
    uint32_t reserved[4];
};

/* One little-endian word. All zero requests a normal null completion in
 * a routed run and is the sole legal word in a passthrough run. */
struct g2cf_mme_compact_slot {
    uint16_t expert_id, m_rows;
};

_Static_assert(G2CF_MME_SRAM_LO + G2CF_MME_SRAM_BYTES == 0u, "SRAM end carry");
_Static_assert(sizeof(struct g2cf_mme_compact_run) == G2CF_MME_COMPACT_RUN_BYTES, "run size");
_Static_assert(offsetof(struct g2cf_mme_compact_run, b) == 0, "run bases");
_Static_assert(offsetof(struct g2cf_mme_compact_run, end) == 16, "run end");
_Static_assert(offsetof(struct g2cf_mme_compact_run, count) == 20, "run count");
_Static_assert(offsetof(struct g2cf_mme_compact_run, stride_bytes) == 24, "run stride");
_Static_assert(offsetof(struct g2cf_mme_compact_run, k) == 28, "run K");
_Static_assert(offsetof(struct g2cf_mme_compact_run, n) == 32, "run N");
_Static_assert(offsetof(struct g2cf_mme_compact_run, max_rows) == 36, "run rows");
_Static_assert(offsetof(struct g2cf_mme_compact_run, flags) == 40, "run flags");
_Static_assert(offsetof(struct g2cf_mme_compact_run, fp8_bias) == 44, "run bias");
_Static_assert(offsetof(struct g2cf_mme_compact_run, reserved) == 48, "run reserved");
_Static_assert(sizeof(struct g2cf_mme_compact_slot) == G2CF_MME_COMPACT_SLOT_BYTES, "compact slot");
_Static_assert(offsetof(struct g2cf_mme_compact_slot, expert_id) == 0, "compact expert");
_Static_assert(offsetof(struct g2cf_mme_compact_slot, m_rows) == 2, "compact rows");

_Static_assert(sizeof(struct g2cf_mme_expert_v2) == 64, "expert size");
_Static_assert(offsetof(struct g2cf_mme_expert_v2, b) == 16, "expert B");
_Static_assert(offsetof(struct g2cf_mme_expert_v2, c) == 32, "expert C");
_Static_assert(offsetof(struct g2cf_mme_expert_v2, k) == 48, "expert geometry");
_Static_assert(offsetof(struct g2cf_mme_expert_v2, flags) == 60, "expert flags");
_Static_assert(sizeof(struct g2cf_mme_slot_v2) == 32, "slot size");
_Static_assert(offsetof(struct g2cf_mme_slot_v2, m_rows) == 12, "slot height");
_Static_assert(offsetof(struct g2cf_mme_slot_v2, fp8_bias) == 16, "slot FP8");
_Static_assert(offsetof(struct g2cf_mme_slot_v2, flags) == 20, "slot flags");

_Static_assert(sizeof(struct g2cf_mme_ctrl_v1) == 128, "g2cf_mme_ctrl_v1 must be 128 bytes");
_Static_assert(offsetof(struct g2cf_mme_ctrl_v1, magic) == G2CF_CTRL_O_MAGIC, "magic offset");
_Static_assert(offsetof(struct g2cf_mme_ctrl_v1, state) == G2CF_CTRL_O_STATE, "state offset");
_Static_assert(offsetof(struct g2cf_mme_ctrl_v1, fault_code) == G2CF_CTRL_O_FAULT_CODE, "fault_code offset");
_Static_assert(offsetof(struct g2cf_mme_ctrl_v1, cfg_seq) == G2CF_CTRL_O_CFG_SEQ, "cfg_seq offset");
_Static_assert(offsetof(struct g2cf_mme_ctrl_v1, ack_seq) == G2CF_CTRL_O_ACK_SEQ, "ack_seq offset");
_Static_assert(offsetof(struct g2cf_mme_ctrl_v1, wd_seq) == G2CF_CTRL_O_WD_SEQ, "wd_seq offset");
_Static_assert(offsetof(struct g2cf_mme_ctrl_v1, win_msb) == G2CF_CTRL_O_WIN_MSB, "win_msb offset");
_Static_assert(offsetof(struct g2cf_mme_ctrl_v1, sync_sob_lbu_addr) == G2CF_CTRL_O_SYNC_SOB_LBU_ADDR, "sync_sob_lbu_addr offset");
_Static_assert(offsetof(struct g2cf_mme_ctrl_v1, f_ecr) == G2CF_CTRL_O_F_ECR, "f_ecr offset");
_Static_assert(offsetof(struct g2cf_mme_ctrl_v1, f_erstatus) == G2CF_CTRL_O_F_ERSTATUS, "f_erstatus offset");

_Static_assert(sizeof(struct g2cf_mme_entry_v1) == 32, "g2cf_mme_entry_v1 must be 32 bytes");
_Static_assert(offsetof(struct g2cf_mme_entry_v1, flags) == 0x00, "entry flags offset");
_Static_assert(offsetof(struct g2cf_mme_entry_v1, operand_sel) == 0x04, "entry operand_sel offset");
_Static_assert(offsetof(struct g2cf_mme_entry_v1, addr_eng0) == 0x08, "entry addr_eng0 offset");
_Static_assert(offsetof(struct g2cf_mme_entry_v1, addr_eng1) == 0x10, "entry addr_eng1 offset");
_Static_assert(offsetof(struct g2cf_mme_entry_v1, fp8_bias) == 0x18, "entry fp8_bias offset");
_Static_assert(offsetof(struct g2cf_mme_entry_v1, sync_target) == 0x1c, "entry sync_target offset");

#endif /* !__ASSEMBLER__ */
#endif /* G2CF_MME_ABI_H */
