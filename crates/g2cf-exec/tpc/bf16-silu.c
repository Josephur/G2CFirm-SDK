// SPDX-License-Identifier: MIT OR Apache-2.0
// One BF16 vector per block, dense [128, blocks] tensors, zero-based grid.
void main(tensor input, tensor output)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    int5 coord = {0, 0, 0, 0, 0};
    for (int block = start[1]; block < end[1]; ++block) {
        coord[1] = block;
        const bfloat128 x = v_bf16_ld_tnsr_b(coord, input);
        const bfloat128 y = x * reciprocal_bf16((bfloat128)1.0f + exp_bf16(-x));
        v_bf16_st_tnsr(coord, output, y);
    }
}
