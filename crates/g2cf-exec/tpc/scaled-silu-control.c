// SPDX-License-Identifier: MIT OR Apache-2.0
// Independent TPC-C reference for the offline Gaudi 2 simulator.
// Select LANES=128 or 256 and define GATED for the extra input.
void main(tensor input, tensor scale,
#ifdef GATED
          tensor gate,
#endif
          tensor output)
{
    const int5 origin = get_index_space_offset();
    const int5 limit = origin + get_index_space_size();
    for (int row = origin[1]; row < limit[1]; ++row) {
#pragma unroll
        for (int col = 0; col < LANES; col += 128) {
            int5 p = {0, 0, 0, 0, 0};
            p[0] = col;
            bfloat128 factor = v_bf16_ld_tnsr_b(p, scale);
            p[1] = row;
            bfloat128 x = v_bf16_mul_b(v_bf16_ld_tnsr_b(p, input), factor);
            bfloat128 y = x * reciprocal_bf16((bfloat128)1.0f + exp_bf16(-x));
#ifdef GATED
            y = v_bf16_mul_b(y, v_bf16_ld_tnsr_b(p, gate));
#endif
            v_bf16_st_tnsr(p, output, y);
        }
    }
}
