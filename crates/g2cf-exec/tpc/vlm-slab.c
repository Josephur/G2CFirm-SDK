// SPDX-License-Identifier: MIT OR Apache-2.0
// H6-free control. Keep a full 72 KiB slab in each worker's 80 KiB
// vector-local memory and require a reversal across the 16 KiB boundary.
__local__ volatile bfloat128 scratch[288];

void main(tensor input, tensor output)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    int5 coord = {0, 0, 0, 0, 0};
    for (int row = start[1]; row < end[1]; ++row) {
        coord[1] = row;
        for (int i = 0; i < 288; ++i) {
            coord[0] = 128 * i;
            scratch[i] = v_bf16_ld_tnsr_b(coord, input);
        }
        for (int i = 0; i < 288; ++i) {
            coord[0] = 128 * i;
            bfloat128 v = scratch[287 - i];
            v_bf16_st_tnsr(coord, output, v);
        }
    }
}
