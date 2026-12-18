#pragma once
// Use a common power-of-two scale per row of features and per column of
// weights. The high components then have an exactly representable FP32 dot
// product. Two further GEMMs recover the residual to first order in FP32.
namespace symmetrix_metal {
constexpr const char* polar_dense_source=R"MSL(
kernel void split_rows(constant P& p,device const float2* x,device float* hi,device float* lo,
                       uint id [[thread_position_in_grid]]) {
    uint row=id/32,lane=id%32,start=row*p.k+p.m;
    float m=0;
    for(uint j=lane;j<p.i;j+=32) m=max(m,abs(x[start+j].x));
    int exp=0;
    frexp(simd_max(m),exp);
    float step=ldexp(1.f,max(exp-p.c,-126));
    for(uint j=lane;j<p.i;j+=32) {
        float2 v=x[start+j];
        float h=rint(v.x/step)*step;
        hi[row*p.i+j]=h;
        lo[row*p.i+j]=(v.x-h)+v.y;
    }
}
kernel void merge_rows(constant P& p,device const float* hi,device const float* lo,
                       device float2* out,uint id [[thread_position_in_grid]]) {
    uint dst=id/p.j*p.l+p.o+id%p.j;
    out[dst]=plus2(out[dst],two_sum(hi[id],lo[id]));
}
)MSL";
} // namespace symmetrix_metal
