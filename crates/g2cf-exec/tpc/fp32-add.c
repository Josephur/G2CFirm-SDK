// SPDX-License-Identifier: MIT OR Apache-2.0
// Add two equal dense FP32 stacks. One grid point is one full 64-lane vector.
void main(tensor lhs, tensor rhs, tensor output)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    int5 coord = {0, 0, 0, 0, 0};
    for (int h = start[2]; h < end[2]; ++h) {
        coord[2] = h;
        for (int row = start[1]; row < end[1]; ++row) {
            coord[1] = row;
            for (int col = start[0]; col < end[0]; ++col) {
                coord[0] = 64 * col;
                float64 a = v_f32_ld_tnsr_b(coord, lhs);
                float64 b = v_f32_ld_tnsr_b(coord, rhs);
                v_f32_st_tnsr(coord, output, v_f32_add_b(a, b));
            }
        }
    }
}
