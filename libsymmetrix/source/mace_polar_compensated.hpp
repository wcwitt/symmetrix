#pragma once
// Initial charges divide by a signed sum of learned weights. Small rounding
// errors in the local trunk can dominate that sum. Carry a residual float
// through the forward network. Adjoint kernels use the high components.
// These error-free transforms require Metal fast math to be disabled.
namespace symmetrix_metal {
constexpr const char* compensated_source=R"metal(
inline float2 scalar(float x) {return float2(x,0.f);}
inline float2 two_sum(float a,float b) {
    float h=a+b,z=h-a;
    return float2(h,(a-(h-z))+(b-z));
}
inline float2 plus2(float2 a,float2 b) {
    float2 s=two_sum(a.x,b.x);
    return two_sum(s.x,s.y+(a.y+b.y));
}
inline float2 times2(float2 a,float2 b) {
    float h=a.x*b.x;
    return two_sum(h,fma(a.x,b.x,-h)+(a.x*b.y+a.y*b.x));
}
inline float2 inv2(float2 a) {
    float2 v=scalar(1.f/a.x);
    return plus2(v,times2(v,plus2(scalar(1),-times2(a,v))));
}
inline float2 sigmoid2(float2 x) {
    if(x.x>40.f) return scalar(1);
    if(x.x< -40.f) return scalar(0);
    // exp(-x) = 2^n exp(r) with |r| <= log(2)/2
    float n=rint(-x.x*1.44269504f);
    float2 r=plus2(-x,times2(scalar(-n),float2(.69314718056f,-1.904654323e-9f)));
    float2 y=scalar(1);
    for(int k=11;k>0;--k) y=plus2(scalar(1),times2(times2(r,y),inv2(scalar(k))));
    return inv2(plus2(scalar(1),ldexp(y,int2(int(n)))));
}
inline float2 cubic2(device const float2* q,float2 t) {
    return plus2(q[0],times2(t,plus2(q[1],times2(t,plus2(q[2],times2(t,q[3]))))));
}
kernel void round2(constant P& p,device const float2* x,device float* y,uint id [[thread_position_in_grid]]) {
    y[id]=x[id].x;
}
kernel void dense2(constant P& p,device const float2* x,device const float2* w,device float2* y,
                   uint id [[thread_position_in_grid]]) {
    uint i=id/p.j,k=id%p.j,b=i*p.l+p.o+k;
    float2 v=y[b];
    for(int q=0;q<p.i;++q) v=plus2(v,times2(x[i*p.k+p.m+q],w[q*p.j+k]));
    y[b]=v;
}
// Four atoms share a weight. Accumulate the two_sum and FMA residuals
// separately, then renormalize once per dot product.
kernel void dense2_tile(constant P& p,device const float2* x,device const float2* w,device float2* y,
                        uint id [[thread_position_in_grid]]) {
    uint i=4*(id/p.j),k=id%p.j,b=i*p.l+p.o+k;
    float2 v[4];
    uint base[4];
    for(uint r=0;r<4;++r) {
        v[r]=i+r<uint(p.n) ? y[b+r*p.l] : float2(0);
        base[r]=min(i+r,uint(p.n-1))*p.k+p.m;
    }
    for(int q=0;q<p.i;++q) {
        float2 t=w[q*p.j+k];
        for(uint r=0;r<4;++r) {
            float2 u=x[base[r]+q];
            float h=u.x*t.x;
            float2 s=two_sum(v[r].x,h);
            v[r].x=s.x;
            v[r].y+=s.y+(fma(u.x,t.x,-h)+(u.y*t.x+u.x*t.y));
        }
    }
    for(uint r=0;r<4;++r)
        if(i+r<uint(p.n)) y[b+r*p.l]=two_sum(v[r].x,v[r].y);
}
kernel void bias2(constant P& p,device float2* y,device const float2* b,device const int* types,
                  uint id [[thread_position_in_grid]]) {
    uint i=id/p.c,k=id%p.c,a=i*p.i+p.j+k;
    y[a]=plus2(y[a],b[(p.k?types[i]:0)*p.c+k]);
}
kernel void activation2(constant P& p,device const float2* x,device float2* y,uint id [[thread_position_in_grid]]) {
    uint i=id/p.c,k=id%p.c,a=i*p.i+p.k+k,b=i*p.j+p.l+k;
    float2 s=times2(float2(p.a,p.b),sigmoid2(x[a]));
    if(!p.m) y[b]=times2(s,x[a]);
    for(int m=0;m<p.m;++m) y[b+m*p.c]=times2(s,x[i*p.i+p.o+m*p.c+k]);
}
kernel void basis2(constant P& p,device const int* start,device const int4* edge,
    device const float2* t,device const float2* Y,device const float2* radial,
    device float2* phi,uint id [[thread_position_in_grid]]) {
    uint i=id/(p.i*p.c),col=id%(p.i*p.c),species=col/p.c,f=col%p.c;
    float2 s[16]={};
    for(int e=start[i];e<start[i+1];++e) if(edge[e].w%p.i==int(species)) {
        float2 r=cubic2(radial+4*((edge[e].w*p.j+edge[e].z)*p.c+f),t[e]);
        for(int m=0;m<16;++m) s[m]=plus2(s[m],times2(Y[16*e+m],r));
    }
    for(int m=0;m<16;++m) phi[(16*i+m)*p.i*p.c+col]=s[m];
}
kernel void density2(constant P& p,device const int* start,device const int4* edge,
    device const float2* t,device const float2* rho,device const float2* x,device float2* y,
    uint id [[thread_position_in_grid]]) {
    uint i=id/32,lane=id%32;
    float2 scale=scalar(1);
    for(int e=start[i];e<start[i+1];++e)
        scale=plus2(scale,cubic2(rho+4*(edge[e].w*p.i+edge[e].z),t[e]));
    scale=inv2(scale);
    for(int k=lane;k<p.c;k+=32) y[i*p.c+k]=times2(scale,x[i*p.c+k]);
}
kernel void polynomial2(constant P& p,device const float2* x,device float2* y,device float2* b,
    device const packed_int3* tree,device const float2* coeff,device const packed_int3* spec,
    device const float2* weights,uint id [[thread_position_in_grid]]) {
    uint i=id/p.c,k=id%p.c,start=i*p.i*p.c+k,xi=16*i*p.c+k,yi=4*i*p.c+k;
    for(int j=0;j<16;++j) b[start+j*p.c]=x[xi+j*p.c];
    for(int t=0;t<p.j;++t) {
        int3 q=tree[t]; uint z=start+q.x*p.c;
        b[z]=plus2(b[z],times2(coeff[t],times2(b[start+q.y*p.c],b[start+q.z*p.c])));
    }
    for(int t=0;t<p.k;++t) {
        int3 q=spec[t]; float2 w=weights[t*p.c+k];
        for(int m=0;m<q.z;++m) {
            uint a=yi+(q.x+m)*p.c,z=start+(q.y+m)*p.c;
            y[a]=plus2(y[a],times2(w,b[z]));
        }
    }
}
kernel void tensor2(constant TPParams& p, device const PathSpec* paths,
    device const Coupling* terms,device const int* owner,device const int* start,
    device const int4* edges,device const float2* loc,device const float2* Y,
    device const float2* radial,device const float2* X,device float2* phi,device const float2* cg,
    uint id [[thread_position_in_grid]]) {
    uint i=id/p.nf, f=id%p.nf;
    PathSpec a=paths[owner[f]];
    uint k=f-a.weight;
    float2 sum[9]={};
    for(int e=start[i];e<start[i+1];++e) {
        int4 edge=edges[e];
        float2 r=cubic2(radial+4*radial_index(p,edge,f),loc[e]);
        uint x=a.xbase*p.n+edge.y*a.xstride+k;
        for(int t=a.begin;t<a.end;++t) {
            Coupling c=terms[t];
            float2 v=times2(r,X[x+c.x*a.channels]);
            sum[c.out]=plus2(sum[c.out],times2(v,times2(Y[e*p.ny+c.y],cg[t])));
        }
    }
    uint o=a.base*p.n+i*a.stride+a.column+k;
    for(int m=0;m<a.rows;++m) phi[o+m*a.step]=sum[m];
}
kernel void conserve2(constant P& p,device const float2* q,device const float2* f,
    device float2* out,uint id [[thread_position_in_grid]]) {
    uint lane=id%32,s=id/32;
    float2 denom=0,delta=0;
    for(int i=lane;i<p.n;i+=32) {
        denom=plus2(denom,f[i*p.c+p.i+s]);
        delta=plus2(delta,-q[8*i+s]);
        if(p.i) delta=plus2(delta,-f[i*p.c+s]);
    }
    for(ushort d=16;d>0;d>>=1) {
        denom=plus2(denom,simd_shuffle_xor(denom,d));
        delta=plus2(delta,simd_shuffle_xor(delta,d));
    }
    float2 c=times2(plus2(delta,scalar(s?p.b:p.a)),denom.x==0.f?scalar(1):inv2(denom));
    for(int i=lane;i<p.n;i+=32) {
        for(int j=0;j<8;j+=2) {
            float2 v=q[8*i+s+j];
            if(p.i) v=plus2(v,f[i*p.c+s+j+(j?2:0)]);
            if(!j) v=plus2(v,times2(f[i*p.c+p.i+s],c));
            out[8*i+s+j]=v;
        }
    }
}

kernel void norm2(constant P& p,device const float2* x,device float2* y,
    device const float2* w,device const float2* b,uint id [[thread_position_in_grid]]) {
    uint row=(id/32)*p.c,lane=id%32;
    float2 mean=0,var=0,scale=inv2(scalar(p.c));
    for(int k=lane;k<p.c;k+=32) mean=plus2(mean,x[row+k]);
    for(ushort d=16;d>0;d>>=1) mean=plus2(mean,simd_shuffle_xor(mean,d));
    mean=times2(scale,mean);
    for(int k=lane;k<p.c;k+=32) {
        float2 v=plus2(x[row+k],-mean);
        var=plus2(var,times2(v,v));
    }
    for(ushort d=16;d>0;d>>=1) var=plus2(var,simd_shuffle_xor(var,d));
    var=plus2(times2(scale,var),scalar(p.a));
    float2 inv=scalar(rsqrt(var.x));
    inv=plus2(inv,times2(.5f*inv,plus2(scalar(1),-times2(var,times2(inv,inv)))));
    for(int k=lane;k<p.c;k+=32) {
        float2 v=plus2(b[k],times2(w[k],times2(plus2(x[row+k],-mean),inv)));
        y[row+k]=times2(v,sigmoid2(v));
    }
}
kernel void channel2(constant P& p,device const float2* x,device const float2* z,
    device float2* y,uint id [[thread_position_in_grid]]) {
    uint i=id/p.c,k=id%p.c,o=i*2*p.c+p.i+k;
    float2 sum=0;
    for(int lm=0;lm<4;++lm) {
        uint j=(4*i+lm)*p.c+k,t=p.j?((2*i+uint(lm>0))*p.c+k):j;
        float2 v=times2(x[j],z[t]);
        if(p.j) y[j]=v;
        else sum=plus2(sum,v);
    }
    if(!p.j) y[o]=sum;
}
kernel void qsum2(constant P& p,device const float2* x,device const float2* z,
    device float2* y,uint id [[thread_position_in_grid]]) {
    y[id]=plus2(x[id],z[id]);
}

// For repeated periodic cells, most structure factors cancel. Represent real
// and imaginary parts as separate high/low pairs until after projection.
inline float2 reduce2(float2 x) {
    for(ushort d=16;d>0;d>>=1) x=plus2(x,simd_shuffle_xor(x,d));
    return x;
}
inline float4 wave2(device const float2* k,device const float2* r) {
    float2 x=0;
    for(int j=0;j<3;++j) x=plus2(x,times2(k[j],r[j]));
    float n=rint(x.x*.63661977237f);
    x=plus2(x,times2(scalar(-n),float2(1.57079632679f,-4.371139e-8f)));
    float2 z=-times2(x,x),c=scalar(1),s=scalar(1);
    // Sine and cosine on [-pi/4,pi/4].
    for(int j=12;j>=2;j-=2) {
        c=plus2(scalar(1),times2(z,times2(c,inv2(scalar(j*(j-1))))));
        s=plus2(scalar(1),times2(z,times2(s,inv2(scalar(j*(j+1))))));
    }
    s=times2(x,s);
    float4 v=(int(n)&1) ? float4(-s,c) : float4(c,s);
    return (int(n)&2) ? -v : v;
}
kernel void structure2(constant P& p,device const float2* pos,device const float2* kv,
    device const float2* basis,device const float2* w,device float4* exact,
    device float2* factors,device const float4* deriv,uint id [[thread_position_in_grid]]) {
    uint j=id/32,k=j/p.c,c=j%p.c,lane=id%32;
    float2 re=0,im=0,d[3]={};
    for(int i=lane;i<p.n;i+=32) {
        float4 z=wave2(kv+4*k,pos+3*i);
        float2 a=times2(basis[4*k],w[4*i*p.c+c]),b=0;
        for(int lm=1;lm<4;++lm) {
            float2 v=w[(4*i+lm)*p.c+c];
            b=plus2(b,times2(basis[4*k+lm],v));
            d[lm%3]+=deriv[4*k+lm].z*v.x*float2(z.z,z.x);
        }
        re=plus2(re,plus2(times2(z.xy,a),times2(z.zw,b)));
        im=plus2(im,plus2(times2(z.xy,b),-times2(z.zw,a)));
    }
    re=reduce2(re); im=reduce2(im);
    float2 val=float2(re.x,im.x);
    if(!lane) {
        exact[j]=float4(re,im);
        factors[4*j]=val;
    }
    for(int a=0;a<3;++a) {
        float2 g=simd_sum(d[a])-kv[4*k+a].x*deriv[4*k].w*val;
        if(!lane) factors[4*j+1+a]=g;
    }
}
// One phase evaluation shared across all four components of a field.
kernel void project2(constant P& p,device const float2* pos,device const float2* kv,
    device const float2* basis,device const float4* factors,device float2* out,
    device const float2* q,device const float2* self_term,device const float2* norms,
    uint id [[thread_position_in_grid]]) {
    uint j=id/32,lane=id%32,i=j/(p.i*p.c),s=j%p.i,c=(j/p.i)%p.c;
    float2 sum[4]={};
    for(int k=lane;k<p.j;k+=32) {
        float4 z=wave2(kv+4*k,pos+3*i),a=factors[k*p.c+c];
        float2 re=plus2(times2(a.xy,z.xy),-times2(a.zw,z.zw));
        float2 im=plus2(times2(a.zw,z.xy),times2(a.xy,z.zw));
        for(int lm=0;lm<4;++lm)
            sum[lm]=plus2(sum[lm],times2(times2(kv[4*k+3],basis[(4*k+lm)*p.i+s]),lm?im:re));
    }
    for(int lm=0;lm<4;++lm) {
        float2 y=times2(float2(p.a,p.b),reduce2(sum[lm]));
        uint x=(4*i+lm)*p.c+c,t=lm*p.i+s;
        if(p.c==2) y=times2(plus2(y,-times2(self_term[t],q[x])),inv2(norms[t]));
        if(!lane) out[x*p.i+s]=y;
    }
}
)metal";

// Use a common power-of-two scale per row of features and per column of
// weights. The high components then have an exactly representable FP32 dot
// product. Two further GEMMs recover the residual to first order in FP32.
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
