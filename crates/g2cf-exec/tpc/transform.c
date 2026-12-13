// SPDX-License-Identifier: MIT OR Apache-2.0
// A full 256-byte vector per point. Treat its bits as 64 u32 lanes.
// The storage format and row pitch come from the tensor descriptor.
void main(tensor input, tensor output, unsigned int mask, unsigned int bias)
{
    int5 index = get_index_space_offset();
    uint64 x = v_u32_ld_tnsr_b(index, input);
    uint64 y = (x ^ mask) + bias;
    v_u32_st_tnsr(index, output, y);
}
