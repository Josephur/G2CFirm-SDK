// SPDX-License-Identifier: MIT OR Apache-2.0
// Single-point publisher. Store two eight-word halves at a word coordinate
// relative to a 128-byte-aligned descriptor base.
void main(tensor source, tensor destination, unsigned int start, unsigned int delta, unsigned int mask)
{
    int5 index = {0, 0, 0, 0, 0};
    uint64 words = v_u32_ld_tnsr_b(index, source);
    uint64 rows = words & 0xffff0000u;
    uint64 ids = ((words & 0xffffu) + delta) & mask;
    uint64 routes = v_u32_sel_neq_u32_b(rows, 0u, rows | ids, 0u);
    index[0] = start;
    v_u32_st_tnsr_partial(index, destination, routes, 7, 0);
    index[0] = start + 8;
    v_u32_st_tnsr_partial(index, destination, routes, 7, 8);
}
