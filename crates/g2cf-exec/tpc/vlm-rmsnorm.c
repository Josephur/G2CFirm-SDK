// SPDX-License-Identifier: MIT OR Apache-2.0
// Generic 4-stream BF16 RMSNorm-like kernel using 12 KiB static VLM
// (4 KiB staged row + 8 KiB staged 1+weight) and live H6 rsqrt_f32 (LUT ID 1).
// Dense tensors: input [2048, 4], weight [2048, 4], output [2048, 4].
// Grid: [1, 4, 1, 1, 1] at base zero. SRF0 holds finite positive FP32 eps bits.
__local__ bfloat128 x_vlm[16];
__local__ float64 w_vlm[32];

void main(tensor input, tensor weight, tensor output, int eps_bits)
{
    const int5 start = get_index_space_offset();
    const int5 end = start + get_index_space_size();
    const float eps = as_float(eps_bits);
    const float64 one = 1.0f;
    const float64 inv_n = 1.0f / 2048.0f;
    const float64 eps_v = eps;

    // Build butterfly shuffle masks for 8-lane FP32 intra-group reduction
    // without extra LUT IDs (only rsqrt_f32 uses immediate BV32 LUT ID 1).
    const uint64 id = read_lane_id_4b_b();
    const uint64 lane = v_u32_and_b(id, 7u);
    const uint64 gbit = v_u32_shl_b(v_u32_and_b(id, 8u), 2u);
    const uint64 base = v_u32_or_b(gbit, 0x80u);
    const uchar256 sh1 = (uchar256)v_u32_or_b(v_u32_xor_b(lane, 1u), base);
    const uchar256 sh2 = (uchar256)v_u32_or_b(v_u32_xor_b(lane, 2u), base);
    const uchar256 sh4 = (uchar256)v_u32_or_b(v_u32_xor_b(lane, 4u), base);

    int5 coord = {0, 0, 0, 0, 0};
    for (int row = start[1]; row < end[1]; ++row) {
        coord[1] = row;
        float64 acc0 = 0.0f;
        float64 acc1 = 0.0f;

        for (int c = 0; c < 16; ++c) {
            coord[0] = c * 128;
            bfloat128 x = v_bf16_ld_tnsr_b(coord, input);
            bfloat128 w = v_bf16_ld_tnsr_b(coord, weight);
            x_vlm[c] = x;

            float128 wf = v_convert_bf16_to_f32_all_b(w);
            w_vlm[2 * c] = v_f32_add_b(wf.v1, one);
            w_vlm[2 * c + 1] = v_f32_add_b(wf.v2, one);

            float128 xf = v_convert_bf16_to_f32_all_b(x);
            acc0 = v_f32_mac_b(xf.v1, xf.v1, acc0);
            acc1 = v_f32_mac_b(xf.v2, xf.v2, acc1);
        }

        float64 s = v_f32_add_b(acc0, acc1);
        s = v_f32_add_b(s, v_f32_mov_dual_group_all_b(s, 0xffffffff, 1, 0, 3, 2, MkWrA(0x3, 0x3, 0x3, 0x3), s));
        s = v_f32_add_b(s, v_f32_mov_dual_group_all_b(s, 0xffffffff, 2, 3, 0, 1, MkWrA(0x3, 0x3, 0x3, 0x3), s));
        s = v_f32_add_b(s, v_f32_mov_group_b(s, 0xffffffff, (0xf << 2) | 0x3, s));
        s = v_f32_add_b(s, v_f32_shuffle_b(s, sh1, 0, s));
        s = v_f32_add_b(s, v_f32_shuffle_b(s, sh2, 0, s));
        s = v_f32_add_b(s, v_f32_shuffle_b(s, sh4, 0, s));

        float64 mean_sq = v_f32_mac_b(s, inv_n, eps_v);
        float64 inv_rms = rsqrt_f32(mean_sq);

        for (int c = 0; c < 16; ++c) {
            coord[0] = c * 128;
            bfloat128 x = x_vlm[c];
            float128 xf = v_convert_bf16_to_f32_all_b(x);
            float128 yf;
            yf.v1 = v_f32_mul_b(v_f32_mul_b(xf.v1, inv_rms), w_vlm[2 * c]);
            yf.v2 = v_f32_mul_b(v_f32_mul_b(xf.v2, inv_rms), w_vlm[2 * c + 1]);
            bfloat128 y = v_convert_f32_to_bf16_all_b(yf);
            v_bf16_st_tnsr(coord, output, y);
        }
    }
}
