// SPDX-License-Identifier: MIT OR Apache-2.0
// Pairwise BF16 transform across two contiguous row halves.
// Input dense shape:  [128, half_chunks, 2, rows]
// Output dense shape: [128, half_chunks, rows]
// Grid: [1, half_chunks, rows, 1, 1] at base zero. SRF0 holds the BF16 bias bits.
void main(tensor input, tensor output, int bias_bits)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const bf16 bias = as_bf16((short)bias_bits);
    int5 in0 = {0, 0, 0, 0, 0};
    int5 in1 = {0, 0, 1, 0, 0};
    int5 out = {0, 0, 0, 0, 0};
    for (int row = start[2]; row < end[2]; ++row) {
        in0[3] = row;
        in1[3] = row;
        out[2] = row;
        for (int chunk = start[1]; chunk < end[1]; ++chunk) {
            in0[1] = chunk;
            in1[1] = chunk;
            out[1] = chunk;
            bfloat128 left = v_bf16_ld_tnsr_b(in0, input);
            bfloat128 right = v_bf16_ld_tnsr_b(in1, input);
            bfloat128 y = v_bf16_mul_b(v_bf16_add_b(left, bias), right);
            v_bf16_st_tnsr(out, output, y);
        }
    }
}
