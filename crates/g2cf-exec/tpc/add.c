// SPDX-License-Identifier: MIT OR Apache-2.0
// One complete 128-lane BF16 vector per work item. SRF0 holds the bias bits.
void main(tensor input, tensor output, int bias_bits)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const bf16 bias = as_bf16((short)bias_bits);
    int5 coord = {0, 0, 0, 0, 0};
    for (int row = start[1]; row < end[1]; ++row) {
        coord[1] = row;
        bfloat128 x = v_bf16_ld_tnsr_b(coord, input);
        bfloat128 y = v_bf16_add_b(x, bias);
        v_bf16_st_tnsr(coord, output, y);
    }
}
