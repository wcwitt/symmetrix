#pragma once
// Pack two real grids into one complex transform. The positive exponent
// matches the direct projection at the model's inverted positions.
namespace symmetrix_metal {
constexpr const char* polar_fft_source=R"MSL(
inline float4 complex_mul2(float4 x,float4 y) {
    return float4(plus2(times2(x.xy,y.xy),-times2(x.zw,y.zw)),
                  plus2(times2(x.zw,y.xy),times2(x.xy,y.zw)));
}
inline float4 complex_add2(float4 x,float4 y) {
    return float4(plus2(x.xy,y.xy),plus2(x.zw,y.zw));
}
kernel void fft_scatter(constant P& p,device const int2* idx,device const float2* corr,
    device const float2* kv,device const float2* basis,device const float4* factors,
    device float4* grid,uint id [[thread_position_in_grid]]) {
    uint D=p.l;
    uint k=id%p.j,h=id/p.j,s=h%p.i,c=(h/p.i)%p.c,l=2*(h/(p.i*p.c));
    float4 a=factors[k*p.c+c];
    float2 f=times2(kv[4*k+3],corr[k]);
    float2 u=times2(f,basis[(4*k+l)*p.i+s]),v=times2(f,basis[(4*k+l+1)*p.i+s]);
    float4 z=float4(times2(a.xy,u),times2(a.zw,u));
    // The scalar uses the real component and the three dipoles use
    // imaginary components. Store both signs of each half-space mode.
    if(l) z=float4(z.zw,-z.xy);
    float4 b=float4(times2(a.xy,v),times2(a.zw,v));
    uint base=h*D*D*D;
    grid[base+idx[k].x]=.5f*complex_add2(z,b);
    grid[base+idx[k].y]=.5f*complex_add2(z,-b)*float4(1,1,-1,-1);
}
kernel void fft_axis(constant P& p,device float4* grid,device const float4* root,
    device const int* rev,uint id [[thread_position_in_grid]],uint lane [[thread_index_in_threadgroup]]) {
    // Each line occupies D/2 consecutive threads in a 128-thread group.
    // The stride selects one of the three axes of the in-place transform.
    uint D=p.l;
    threadgroup float4 scratch[256];
    uint t=id%(D/2),line=id/(D/2),s=p.k;
    uint base=(line/s)*D*s+line%s,off=(lane-t)*2;
    scratch[off+rev[t]]=grid[base+t*s];
    scratch[off+rev[t+D/2]]=grid[base+(t+D/2)*s];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint j=1;j<D;j*=2) {
        uint u=off+2*(t&~(j-1))+(t&(j-1));
        float4 a=scratch[u],b=complex_mul2(scratch[u+j],root[(t&(j-1))*(D/(2*j))]);
        scratch[u]=complex_add2(a,b);
        scratch[u+j]=complex_add2(a,-b);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    grid[base+t*s]=scratch[off+t];
    grid[base+(t+D/2)*s]=scratch[off+t+D/2];
}
kernel void fft_interpolate(constant P& p,device const int* first,device const float2* weights,
    device const float4* grid,device float2* out,device const float2* q,device const float2* self_term,
    device const float2* norms,uint id [[thread_position_in_grid]]) {
    uint D=p.l;
    uint i=(id/32)%p.n,h=(id/32)/p.n,s=h%p.i,c=(h/p.i)%p.c,l=2*(h/(p.i*p.c));
    uint x0=first[3*i],y0=first[3*i+1],z0=first[3*i+2];
    float2 a=0,b=0;
    for(uint step=id%32;step<fft_order*fft_order;step+=32){
        uint y=step%fft_order,z=step/fft_order;
        uint base=h*D*D*D+D*(((y+y0)&(D-1))+D*((z+z0)&(D-1)));
        float2 real=0,imag=0;
        for(uint x=0;x<fft_order;++x) {
            float4 node=grid[base+((x+x0)&(D-1))];
            float2 w=weights[3*i*fft_order+x];
            real=plus2(real,times2(w,node.xy));
            imag=plus2(imag,times2(w,node.zw));
        }
        float2 w=times2(weights[(3*i+1)*fft_order+y],weights[(3*i+2)*fft_order+z]);
        a=plus2(a,times2(w,real));b=plus2(b,times2(w,imag));
    }
    for(uint d=0;d<2;++d) {
        uint x=(4*i+l+d)*p.c+c,t=(l+d)*p.i+s;
        float2 y=times2(float2(p.a,p.b),reduce2(d?b:a));
        if(p.c==2) y=times2(plus2(y,-times2(self_term[t],q[x])),inv2(norms[t]));
        if(id%32==0) out[x*p.i+s]=y;
    }
}
)MSL";
} // namespace symmetrix_metal
