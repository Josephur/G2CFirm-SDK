// SPDX-License-Identifier: MIT OR Apache-2.0
// Publish Compact MME 32-bit route words from a resident u32 template table.
// Each word packs expert_id in bits 15:0 and m_rows in bits 31:16.
// Input dense shape:  [64, chunks] of u32
// Output dense shape: [64, chunks] of u32
// Grid: [1, chunks, 1, 1, 1] at base zero.
// SRF0 = id_delta (added to expert_id on active words where m_rows != 0)
// SRF1 = id_mask  (bitmask applied to expert_id + id_delta; 0xFFFF for identity)
void main(tensor input, tensor output, unsigned int id_delta, unsigned int id_mask)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const uint64 hi_mask = 0xFFFF0000u;
    const uint64 lo_mask = 0x0000FFFFu;
    int5 coord = {0, 0, 0, 0, 0};
    for (int chunk = start[1]; chunk < end[1]; ++chunk) {
        coord[1] = chunk;
        uint64 word = v_u32_ld_tnsr_b(coord, input);
        uint64 rows = word & hi_mask;
        uint64 next = rows | (((word & lo_mask) + id_delta) & id_mask);
        uint64 out = v_u32_sel_neq_u32_b(rows, 0u, next, 0u);
        v_u32_st_tnsr(coord, output, out);
    }
}
