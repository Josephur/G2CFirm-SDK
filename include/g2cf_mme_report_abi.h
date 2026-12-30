/* SPDX-License-Identifier: Apache-2.0 OR MIT
 * Optional drained completion reports. The 128-byte G2M1 ABI is unchanged.
 * All fields are little-endian. Include from C11 or assembly.
 */
#ifndef G2CF_MME_REPORT_ABI_H
#define G2CF_MME_REPORT_ABI_H
#include "g2cf_mme_abi.h"

#define G2CF_MME_CAP_REPORTS           0x200
#define G2CF_MME_REPORT_MAGIC          0x31523247 /* G2R1 */
#define G2CF_MME_REPORT_ABI            1
#define G2CF_MME_REPORT_DCCM_OFF       0x2480
#define G2CF_MME_REPORT_PORT_BYTES     64
#define G2CF_MME_REPORT_BYTES          256
#define G2CF_MME_REPORT_PAIR_BYTES     512
#define G2CF_MME_REPORT_ALIGN          128
#define G2CF_MME_REPORT_ERROR          0x80000000
#define G2CF_MME_REPORT_O_SEQ          0x08
#define G2CF_MME_REPORT_O_ACK          0x0c
#define G2CF_MME_REPORT_O_LO           0x10
#define G2CF_MME_REPORT_O_HI           0x14
#define G2CF_MME_REPORT_O_BYTES        0x18
#define G2CF_MME_REPORT_O_STATUS       0x1c
#define G2CF_MME_REPORT_O_MSB          0x20
#define G2CF_MME_REPORT_O_LSB          0x24
#define G2CF_MME_REPORT_O_OFS          0x28
#define G2CF_MME_REPORT_O_RESERVED     0x2c
#define G2CF_MME_REPORT_O_COMMIT       0x80
#define G2CF_MME_REPORT_O_INVERSE      0x84
#define G2CF_MME_REPORT_O_CHECK        0x88

#ifndef __ASSEMBLER__
/* The host owns only seq and the three destination words. Install the
 * same dedicated allocation on both ARCs once, with no work outstanding.
 * Request only after a full drain. Publish seq last, starting at 1.
 * Reuse the allocation only after both exact acks and complete readback.
 * No sequence wrap. Bit 31 of ack indicates refusal. */
struct g2cf_mme_report_port_v1 {
    uint32_t magic, abi_version, seq, ack;
    uint32_t base_lo, base_hi, bytes, status;
    uint32_t win_msb, win_lsb, win_ofs;
    uint32_t reserved[5];
};

/* ARC 31 owns offset 0, ARC 32 owns offset 256. The snapshot includes
 * the G2M1 magic, ABI, capabilities, state and every trap register.
 * check[i] = snapshot_word[i + 2] XOR seq. Check both constant identity
 * words independently. Never use seq alone as evidence of completion. */
struct g2cf_mme_report_v1 {
    struct g2cf_mme_ctrl_v1 snapshot;
    uint32_t seq, inverse;
    uint32_t check[30];
};

#define G2CF_REPORT_ASSERT(type, field, offset) \
    _Static_assert(offsetof(struct type, field) == (offset), #field " offset")
#define G2CF_PORT_ASSERT(field, offset) G2CF_REPORT_ASSERT(g2cf_mme_report_port_v1, field, offset)
G2CF_PORT_ASSERT(magic, 0);
G2CF_PORT_ASSERT(abi_version, 4);
G2CF_PORT_ASSERT(seq, G2CF_MME_REPORT_O_SEQ);
G2CF_PORT_ASSERT(ack, G2CF_MME_REPORT_O_ACK);
G2CF_PORT_ASSERT(base_lo, G2CF_MME_REPORT_O_LO);
G2CF_PORT_ASSERT(base_hi, G2CF_MME_REPORT_O_HI);
G2CF_PORT_ASSERT(bytes, G2CF_MME_REPORT_O_BYTES);
G2CF_PORT_ASSERT(status, G2CF_MME_REPORT_O_STATUS);
G2CF_PORT_ASSERT(win_msb, G2CF_MME_REPORT_O_MSB);
G2CF_PORT_ASSERT(win_lsb, G2CF_MME_REPORT_O_LSB);
G2CF_PORT_ASSERT(win_ofs, G2CF_MME_REPORT_O_OFS);
G2CF_PORT_ASSERT(reserved, G2CF_MME_REPORT_O_RESERVED);
G2CF_REPORT_ASSERT(g2cf_mme_report_v1, snapshot, 0);
G2CF_REPORT_ASSERT(g2cf_mme_report_v1, seq, G2CF_MME_REPORT_O_COMMIT);
G2CF_REPORT_ASSERT(g2cf_mme_report_v1, inverse, G2CF_MME_REPORT_O_INVERSE);
G2CF_REPORT_ASSERT(g2cf_mme_report_v1, check, G2CF_MME_REPORT_O_CHECK);
#undef G2CF_PORT_ASSERT
#undef G2CF_REPORT_ASSERT
_Static_assert(sizeof(struct g2cf_mme_report_port_v1) == G2CF_MME_REPORT_PORT_BYTES, "port size");
_Static_assert(sizeof(struct g2cf_mme_report_v1) == G2CF_MME_REPORT_BYTES, "record size");
_Static_assert(2 * G2CF_MME_REPORT_BYTES == G2CF_MME_REPORT_PAIR_BYTES, "pair size");
#endif
#endif
