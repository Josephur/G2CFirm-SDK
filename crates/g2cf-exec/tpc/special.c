// SPDX-License-Identifier: MIT OR Apache-2.0
// One FP32 vector per TPC. The control uses identical tensor bindings.
void main(tensor input, tensor a, tensor b, tensor c)
{
    const int5 pos = get_index_space_offset();
    float64 x = v_f32_ld_tnsr_b(pos, input);
#ifdef CONTROL
    v_f32_st_tnsr(pos, a, x);
    v_f32_st_tnsr(pos, b, x);
    v_f32_st_tnsr(pos, c, x);
#elif defined(RECIP_EXP)
    v_f32_st_tnsr(pos, a, reciprocal_f32(x));
    v_f32_st_tnsr(pos, b, exp_f32(x));
    v_f32_st_tnsr(pos, c, v_sigmoid_f32(x));
#else
    v_f32_st_tnsr(pos, a, tanh_f32(x));
    v_f32_st_tnsr(pos, b, rsqrt_f32(x));
    v_f32_st_tnsr(pos, c, sqrt_f32(x));
#endif
}
