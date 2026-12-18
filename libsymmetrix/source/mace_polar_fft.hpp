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

// The mesh path uses the same stencil for particle assignment and interpolation.
// Both transforms use the positive exponent. Sampling the negative mode during
// unpacking gives the negative exponent needed for the structure factors.
constexpr const char* polar_mesh_source=R"MSL(
kernel void mesh_assign(constant P& p,device const int* first,device const float2* weights,
    device const int* offset,device const int* atoms,device const float2* q,
    device const float* dual,device float4* grid,uint id [[thread_position_in_grid]]) {
    uint D=p.l,mask=D-1,x=id&mask,y=(id/D)&mask,z=(id/(D*D))&mask;
    uint h=id/(D*D*D),s=h%p.i,c=(h/p.i)%p.c,l=2*(h/(p.i*p.c));
    uint tile=x/mesh_tile+(D/mesh_tile)*(y/mesh_tile+(D/mesh_tile)*(z/mesh_tile));
    float4 sum=0;
    for(int j=offset[tile];j<offset[tile+1];++j) {
        uint i=atoms[j],a=(x-first[3*i])&mask,b=(y-first[3*i+1])&mask,d=(z-first[3*i+2])&mask;
        if(max(a,max(b,d))>=p.o) continue;
        device const float2* w=weights+3*i*p.o;
        float2 t=times2(w[a],times2(w[p.o+b],w[2*p.o+d]));
        uint u=((4*i+l)*p.c+c)*p.i+s,v=u+p.c*p.i;
        float2 re=p.m?scalar(dual[u]):q[u],im=p.m?scalar(dual[v]):q[v];
        sum=complex_add2(sum,float4(times2(t,re),times2(t,im)));
    }
    grid[id]=sum;
}
kernel void mesh_structure(constant P& p,device const int2* idx,device const float2* corr,
    device const float4* grid,device const float2* kv,device const float2* basis,
    device const float4* deriv,device float4* exact,device float2* factors,
    uint j [[thread_position_in_grid]]) {
    uint k=j/p.c,c=j%p.c,D=p.l;
    float4 sum=0;
    float2 sigma=0,d[3]={};
    for(uint l=0;l<4;l+=2) for(uint s=0;s<p.i;++s) {
        uint base=((l/2*p.c+c)*p.i+s)*D*D*D;
        float4 neg=grid[base+idx[k].y],pos=grid[base+idx[k].x]*float4(1,1,-1,-1);
        float4 a=.5f*complex_add2(neg,pos),b=.5f*complex_add2(neg,-pos);
        for(uint r=0;r<2;++r) {
            uint lm=l+r,t=(4*k+lm)*p.i+s;
            // The sine channel contributes i times the second real field,
            // cancelling the -i in unpacking. Dipoles use imaginary bases.
            float4 f=r?b:(l?float4(-a.zw,a.xy):a);
            float2 weight=times2(corr[k],basis[t]);
            float4 term=float4(times2(weight,f.xy),times2(weight,f.zw));
            sum=complex_add2(sum,term);
            sigma+=deriv[t].w*term.xz;
            if(lm) d[lm%3]+=deriv[t].z*corr[k].x*f.xz;
        }
    }
    exact[j]=sum;
    factors[4*j]=sum.xz;
    for(uint a=0;a<3;++a) factors[4*j+1+a]=d[a]-kv[4*k+a].x*sigma;
}
// Gather field values and their three derivatives in grid coordinates.
// Order-p weights and the adjacent order-(p-1) differences come from one
// recurrence. The derivative here is of the interpolant actually evaluated.
kernel void mesh_interpolate(constant P& p,device const int* first,device const float2* weights,
    device const float4* grid,device float2* out,device const float2* q,device const float2* self_term,
    device const float2* norms,device const float* dw,device packed_float3* grad,
    device float* dq,uint id [[thread_position_in_grid]]) {
    uint D=p.l,i=(id/32)%p.n,h=(id/32)/p.n,s=h%p.i,c=(h/p.i)%p.c,l=2*(h/(p.i*p.c));
    uint x0=first[3*i],y0=first[3*i+1],z0=first[3*i+2];
    float4 sum=0;
    float2 gx=0,gy=0,gz=0;
    for(uint step=id%32;step<p.o*p.o;step+=32) {
        uint y=step%p.o,z=step/p.o;
        uint base=h*D*D*D+D*(((y+y0)&(D-1))+D*((z+z0)&(D-1)));
        float4 sx=0;
        float2 dx=0;
        for(uint x=0;x<p.o;++x) {
            float4 node=grid[base+((x+x0)&(D-1))];
            uint a=3*i*p.o+x;
            float2 w=weights[a];
            sx=complex_add2(sx,float4(times2(w,node.xy),times2(w,node.zw)));
            dx+=dw[a]*node.xz;
        }
        uint b=(3*i+1)*p.o+y,d=(3*i+2)*p.o+z;
        float2 w=times2(weights[b],weights[d]);
        sum=complex_add2(sum,float4(times2(w,sx.xy),times2(w,sx.zw)));
        gx+=w.x*dx;
        gy+=dw[b]*weights[d].x*sx.xz;
        gz+=weights[b].x*dw[d]*sx.xz;
    }
    gx=simd_sum(gx);gy=simd_sum(gy);gz=simd_sum(gz);
    for(uint r=0;r<2;++r) {
        uint x=(4*i+l+r)*p.c+c,t=(l+r)*p.i+s;
        float2 y=times2(float2(p.a,p.b),reduce2(r?sum.zw:sum.xy));
        if(id%32==0) {
            grad[x*p.i+s]=packed_float3(p.a*float3(gx[r],gy[r],gz[r]));
            if(p.m) dq[x]+=y.x;
            else {
                if(p.c==2) y=times2(plus2(y,-times2(self_term[t],q[x])),inv2(norms[t]));
                out[x*p.i+s]=y;
            }
        }
    }
}
kernel void mesh_force(constant P& p,device const packed_float3* grad,device const float* w,
    device const packed_float3* reciprocal,device packed_float3* forces,uint i [[thread_position_in_grid]]) {
    float3 g=0;
    for(uint j=i*p.c*4*p.i;j<(i+1)*p.c*4*p.i;++j) g+=float3(grad[j])*w[j];
    float3 f=0;
    for(uint j=0;j<3;++j) f+=g[j]*float3(reciprocal[j]);
    // The positions are inverted, so +dE/dx already has the sign of a force.
    forces[i]=packed_float3(float3(forces[i])+p.a*f);
}
)MSL";
} // namespace symmetrix_metal
