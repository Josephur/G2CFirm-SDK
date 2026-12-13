// SPDX-License-Identifier: MIT OR Apache-2.0
// Optional benchmark controls compiled offline. No compiler inputs to Rust generation.
// Define exactly one operation. All rows in a box are complete groups.
#ifndef GROUP
#define GROUP 1
#endif

#if defined(SILU) || defined(SILU_MUL)
void main(tensor input,
#ifdef SILU_MUL
          tensor gate,
#endif
          tensor output)
{
    const int5 origin = get_index_space_offset();
    const int5 limit = origin + get_index_space_size();
    for (int base = origin[1]; base < limit[1]; base += GROUP) {
#pragma unroll
        for (int i = 0; i < GROUP; ++i) {
            int5 p = {0, 0, 0, 0, 0};
            p[1] = base + i;
            bfloat128 x = v_bf16_ld_tnsr_b(p, input);
            bfloat128 y = x * reciprocal_bf16((bfloat128)1.0f + exp_bf16(-x));
#ifdef SILU_MUL
            y = v_bf16_mul_b(y, v_bf16_ld_tnsr_b(p, gate));
#endif
            v_bf16_st_tnsr(p, output, y);
        }
    }
}
#else
void main(tensor input,
#ifdef RMS
          tensor weight,
#endif
          tensor output
#ifdef RMS
          , int eps_bits
#endif
          )
{
    const int5 origin = get_index_space_offset();
    const int5 limit = origin + get_index_space_size();
    const uint64 id = read_lane_id_4b_b();
    const uint64 lane = v_u32_and_b(id, 7u);
    const uint64 flags = v_u32_or_b(v_u32_shl_b(v_u32_and_b(id, 8u), 2u), 0x80u);
    const uchar256 peer1 = (uchar256)v_u32_or_b(v_u32_xor_b(lane, 1u), flags);
    const uchar256 peer2 = (uchar256)v_u32_or_b(v_u32_xor_b(lane, 2u), flags);
    const uchar256 peer4 = (uchar256)v_u32_or_b(v_u32_xor_b(lane, 4u), flags);

    for (int base = origin[1]; base < limit[1]; base += GROUP) {
#pragma unroll
        for (int i = 0; i < GROUP; ++i) {
            int5 p = {0, 0, 0, 0, 0};
            p[1] = base + i;
            float64 lo = 0.0f, hi = 0.0f;
#ifdef KEEP
            bfloat128 saved[LANES / 128];
#endif
#pragma unroll
            for (int j = 0; j < LANES / 128; ++j) {
                p[0] = j * 128;
                bfloat128 x = v_bf16_ld_tnsr_b(p, input);
#ifdef KEEP
                saved[j] = x;
#endif
                float128 f = v_convert_bf16_to_f32_all_b(x);
#ifdef SUM
                lo = v_f32_add_b(lo, f.v1);
                hi = v_f32_add_b(hi, f.v2);
#else
                lo = v_f32_mac_b(f.v1, f.v1, lo);
                hi = v_f32_mac_b(f.v2, f.v2, hi);
#endif
            }
            float64 v = lo + hi;
            v += v_f32_mov_dual_group_all_b(v, 0xffffffff, 1, 0, 3, 2, MkWrA(3, 3, 3, 3), v);
            v += v_f32_mov_dual_group_all_b(v, 0xffffffff, 2, 3, 0, 1, MkWrA(3, 3, 3, 3), v);
            v += v_f32_mov_group_b(v, 0xffffffff, 63, v);
            v += v_f32_shuffle_b(v, peer1, 0, v);
            v += v_f32_shuffle_b(v, peer2, 0, v);
            v += v_f32_shuffle_b(v, peer4, 0, v);
#ifdef RMS
            float64 m = v_f32_mac_b(v, (float64)(1.0f / LANES), (float64)as_float(eps_bits));
            float64 inv = rsqrt_f32(m);
#pragma unroll
            for (int j = 0; j < LANES / 128; ++j) {
                p[0] = j * 128;
#ifdef KEEP
                bfloat128 x = saved[j];
#else
                bfloat128 x = v_bf16_ld_tnsr_b(p, input);
#endif
                float128 f = v_convert_bf16_to_f32_all_b(x);
                float128 w = v_convert_bf16_to_f32_all_b(v_bf16_ld_tnsr_b(p, weight));
                float128 y;
                y.v1 = v_f32_mul_b(v_f32_mul_b(f.v1, inv), v_f32_add_b(w.v1, 1.0f));
                y.v2 = v_f32_mul_b(v_f32_mul_b(f.v2, inv), v_f32_add_b(w.v2, 1.0f));
                v_bf16_st_tnsr(p, output, v_convert_f32_to_bf16_all_b(y));
            }
#else
            p[0] = 0;
            v_f32_st_tnsr(p, output, v);
#endif
        }
    }
}
#endif
