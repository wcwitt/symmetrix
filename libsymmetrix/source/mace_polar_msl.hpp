#pragma once
#include "metal_tensor_product.hpp"

// Appended to tensor_source so both layers use the same spline convention.
namespace symmetrix_metal {
constexpr const char* polar_struct=R"metal(
struct P { int n,c,i,j,k,l,m,o; float a,b; };
)metal";
constexpr const char* polar_source=R"metal(
inline float sigmoid(float x) {return 1.f/(1.f+exp(-x));}
inline float dsilu(float x,float s) {return s*(1.f+x*(1.f-s));}

// FP32 adjoints. Large dense gradients use MPS.
kernel void dense(constant P& p,device float* x,device const float* w,device const float* y,
                  uint id [[thread_position_in_grid]]) {
    uint node=id/p.i,k=id%p.i;
    float v=0;
    for(int q=0;q<p.j;++q) v+=y[node*p.l+p.o+q]*w[k*p.j+q];
    x[node*p.k+p.m+k]+=v;
}
kernel void activation(constant P& p,device const float* x,
                       device float* dx,device const float* dy,uint id [[thread_position_in_grid]]) {
    uint i=id/p.c,k=id%p.c,a=i*p.i+p.k+k,b=i*p.j+p.l+k;
    float z=x[a],s=sigmoid(z);
    if(!p.m) {
        dx[a]+=p.a*dsilu(z,s)*dy[b];
    } else {
        float dot=0;
        for(int m=0;m<p.m;++m) {
            uint pos=i*p.i+p.o+m*p.c+k;
            dx[pos]+=p.a*s*dy[b+m*p.c];
            dot+=x[pos]*dy[b+m*p.c];
        }
        dx[a]+=p.a*s*(1.f-s)*dot;
    }
}
kernel void polar_basis_force(constant P& p,device const int4* edge,device const float4* geom,
    device const float4* Y,device const float4* radial,device const float* adj,
    device packed_float3* force,uint id [[thread_position_in_grid]]) {
    uint e=id/32,lane=id%32;
    int4 ij=edge[e]; float3 d=0;
    for(int f=lane;f<p.c;f+=32) {
        float4 q=radial[(ij.w*p.j+ij.z)*p.c+f];
        float4 b=0;
        for(int m=0;m<16;++m) b+=Y[16*e+m]*adj[((ij.x*16+m)*p.i+ij.w%p.i)*p.c+f];
        d-=b.xyz*eval_r(q,geom[e].w)+geom[e].xyz*(b.w*eval_dr(q,geom[e].w));
    }
    d=simd_sum(d);
    if(!lane) force[e]=packed_float3(float3(force[e])+d);
}
kernel void density(constant P& p,device const int* start,device const int4* edge,
    device const float4* geom,device const float4* rho,device const float* x,
    device float* dx,device const float* dy,device packed_float3* force,uint id [[thread_position_in_grid]]) {
    uint i=id/32,lane=id%32;
    float scale=0,ds=0;
    for(int e=start[i]+int(lane);e<start[i+1];e+=32)
        scale+=eval_r(rho[edge[e].w*p.i+edge[e].z],geom[e].w);
    scale=1.f/(1.f+simd_sum(scale));
    for(int k=lane;k<p.c;k+=32) {
        uint j=i*p.c+k;
        dx[j]+=scale*dy[j]; ds+=x[j]*dy[j];
    }
    ds=simd_sum(ds)*scale*scale;
    for(int e=start[i]+int(lane);e<start[i+1];e+=32) {
        float dr=eval_dr(rho[edge[e].w*p.i+edge[e].z],geom[e].w);
        force[e]=packed_float3(float3(force[e])+geom[e].xyz*(ds*dr));
    }
}
kernel void polynomial(constant P& p,device const float* x,device float* y,device float* dx,
    device const float* dy,device float* b,device float* db,device const packed_int3* tree,
    device const float* coeff,device const packed_int3* spec,device const float* weights,
    uint id [[thread_position_in_grid]]) {
    uint i=id/p.c,k=id%p.c,start=i*p.i*p.c+k,xi=16*i*p.c+k,yi=4*i*p.c+k;
    for(int t=0;t<p.k;++t) {
        int3 q=spec[t]; float w=weights[t*p.c+k];
        for(int m=0;m<q.z;++m) {
            uint a=yi+(q.x+m)*p.c,z=start+(q.y+m)*p.c;
            db[z]+=w*dy[a];
        }
    }
    for(int t=p.j-1;t>=0;--t) {
        int3 q=tree[t]; float d=coeff[t]*db[start+q.x*p.c];
        db[start+q.y*p.c]+=d*b[start+q.z*p.c];
        db[start+q.z*p.c]+=d*b[start+q.y*p.c];
    }
    for(int j=0;j<16;++j) dx[xi+j*p.c]+=db[start+j*p.c];
}

// Layer normalization with learned affine scale, followed by SiLU.
kernel void normalize_hidden(constant P& p,device const float* x,
    device float* dx,device const float* dy,device const float* w,device const float* b,
    uint id [[thread_position_in_grid]]) {
    uint row=(id/32)*p.c,lane=id%32;
    float mean=0,var=0;
    for(int k=lane;k<p.c;k+=32) mean+=x[row+k];
    mean=simd_sum(mean)/p.c;
    for(int k=lane;k<p.c;k+=32) {float v=x[row+k]-mean; var+=v*v;}
    float inv=rsqrt(simd_sum(var)/p.c+p.a);
    float2 dot=0;
    for(int k=lane;k<p.c;k+=32) {
        float z=(x[row+k]-mean)*inv,v=z*w[k]+b[k],s=sigmoid(v);
        dot+=float2(1,z)*(w[k]*dsilu(v,s)*dy[row+k]);
    }
    dot=simd_sum(dot)/p.c;
    for(int k=lane;k<p.c;k+=32) {
        float z=(x[row+k]-mean)*inv,v=z*w[k]+b[k];
        dx[row+k]+=inv*(w[k]*dsilu(v,sigmoid(v))*dy[row+k]-dot.x-z*dot.y);
    }
}
// The contraction produces a scalar per channel. Modulation uses a scalar
// per degree, shared by the magnetic components of that degree.
kernel void channel_product(constant P& p, device const float* x,device const float* z,
    device float* dx,device float* dz,device const float* dy,
    uint id [[thread_position_in_grid]]) {
    uint i=id/p.c,k=id%p.c,o=i*2*p.c+p.i+k;
    for(int lm=0;lm<4;++lm) {
        uint j=(4*i+lm)*p.c+k,t=p.j?((2*i+uint(lm>0))*p.c+k):j;
        float d=dy[p.j?j:o];
        dx[j]+=d*z[t]; dz[t]+=d*x[j];
    }
}
kernel void qsum(constant P& p, device const float* a,device const float* b,
    device float* y,device float* da,device float* db,device const float* dy,
    uint id [[thread_position_in_grid]]) {
    da[id]+=dy[id]; db[id]+=dy[id];
}
// Normalize the two spin channels separately, including the derivative of
// the global Fukui weights. The first readout only contains these two weights.
kernel void conserve(constant P& p,device const float* q,device const float* f,device float* out,
    device float* dq,device float* df,device const float* dout,uint id [[thread_position_in_grid]]) {
    uint lane=id%32,s=id/32;
    float3 sums=0;
    for(int i=lane;i<p.n;i+=32) {
        float weight=f[i*p.c+p.i+s],raw=q[8*i+s]+(p.i?f[i*p.c+s]:0.f);
        sums+=float3(weight,raw,weight*dout[8*i+s]);
    }
    sums=simd_sum(sums);
    float denom=sums.x==0.f?1.f:sums.x,c=(s?p.b:p.a)-sums.y;
    float correction=sums.z/denom;
    for(int i=lane;i<p.n;i+=32) {
        uint w=i*p.c+p.i+s;
        for(int lm=0;lm<4;++lm) {
            uint j=i*8+lm*2+s,k=i*p.c+lm*2+s+(lm?2:0);
            float g=dout[j]-(lm?0.f:correction);
            dq[j]+=g;
            if(p.i) df[k]+=g;
            if(!lm) df[w]+=c*(sums.x==0.f?dout[j]:g/denom);
        }
    }
}
kernel void spin_sum(constant P& p,device const float2* q,device float2* rho,uint id [[thread_position_in_grid]]) {
    rho[id]=plus2(q[2*id],q[2*id+1]);
}
kernel void polar_energy(constant P& p,device const float* h,device const float* w,
    device const float* local_energy,device const float* electron,device const float* rho,
    device const float* psi,device float* energy,device float* dh,device float* dlocal,
    device float* de,device float* dq,uint id [[thread_position_in_grid]]) {
    uint i=id/32,lane=id%32;
    float y=0;
    for(int k=lane;k<p.c;k+=32) {
        uint j=i*4*p.c+k;
        y+=h[j]*w[k]; dh[j]=w[k];
    }
    y=simd_sum(y);
    if(!lane) {
        for(int lm=0;lm<4;++lm) {
            uint j=4*i+lm;
            y+=rho[j]*psi[j];
            dq[2*j]=dq[2*j+1]=2.f*psi[j];
        }
        energy[i]=y+local_energy[i]+electron[i];
        dlocal[i]=1; de[i]=1;
    }
}

// Direct reciprocal-space sums on the half sphere. Each basis entry packs
// the complex value, the imaginary vector derivative and sigma squared.
inline float2 cmul(float2 a,float2 b) {
    return float2(a.x*b.x-a.y*b.y,a.y*b.x+a.x*b.y);
}
// The phase error from a plain float dot grows with the cell dimensions.
inline float2 phase(float3 k,float3 r,float3 dk,float3 dr) {
    float2 a=0;
    for(int j=0;j<3;++j)
        a=plus2(a,times2(float2(k[j],dk[j]),float2(r[j],dr[j])));
    float c,s=sincos(a.x,c);
    return float2(c-s*a.y,s+c*a.y);
}
// For each (k, spin) contract the structure factor with the basis and its
// three k derivatives. No array of size n_atoms times n_k is retained.
kernel void structure(constant P& p,device const packed_float3* pos,device const float4* kv,
    device const float4* basis,device const float* w,device float2* out,
    device const packed_float3* dr,device const packed_float3* dk,
    uint id [[thread_position_in_grid]]) {
    uint j=id/32,k=j/p.c,c=j%p.c,lane=id%32;
    float3 v=kv[k].xyz;
    float2 val=0,sigma=0,d[3]={};
    for(int i=lane;i<p.n;i+=32) {
        float2 z=phase(-v,pos[i],-float3(dk[k]),dr[i]);
        for(int lm=0;lm<4;++lm) for(int s=0;s<p.i;++s) {
            float4 b=basis[(4*k+lm)*p.i+s];
            float2 r=z*w[((4*i+lm)*p.c+c)*p.i+s],t=cmul(b.xy,r);
            val+=t;
            sigma+=b.w*t;
            if(lm) d[lm%3]+=b.z*float2(-r.y,r.x);
        }
    }
    val=simd_sum(val);
    if(!lane) out[4*j]=val;
    for(int a=0;a<3;++a) {
        float2 g=simd_sum(d[a]-v[a]*sigma);
        if(!lane) out[4*j+1+a]=g;
    }
}
// Each field update projects the two spin channels back onto four
// multipoles. All eight values use the same phase and inverse k squared.
kernel void project_field(constant P& p,device const packed_float3* pos,device const float4* kv,
    device const float4* basis,device const float2* factors,device float* out,
    device const packed_float3* dr,device const packed_float3* dk,
    uint id [[thread_position_in_grid]]) {
    uint i=id/32,lane=id%32;
    float2 sum[8]={};
    for(int k=lane;k<p.j;k+=32) {
        float2 wave=phase(kv[k].xyz,pos[i],dk[k],dr[i]);
        for(int c=0;c<2;++c) {
            float2 z=cmul(factors[4*(2*k+c)],wave);
            for(int lm=0;lm<4;++lm) {
                int j=2*lm+c;
                sum[j]=plus2(sum[j],times2(scalar(kv[k].w),scalar(dot(basis[4*k+lm].xy,z))));
            }
        }
    }
    for(int j=0;j<8;++j) {
        float2 result=reduce2(sum[j]);
        if(!lane) out[8*i+j]+=p.a*result.x;
    }
}
kernel void convert_field(constant P& p,device const float* q,device float* v,
    device const float2* constants,device float* dq,device const float* dv,
    uint id [[thread_position_in_grid]]) {
    float sum=0;
    for(int s=0;s<p.i;++s) {
        uint x=id*p.i+s;
        float2 a=constants[((id/2)%4)*p.i+s];
        v[x]=dv[x]/a.y;
        sum-=v[x]*a.x;
    }
    dq[id]+=sum;
}
kernel void phase_force(constant P& p,device const packed_float3* pos,device const float4* kv,
    device const float4* basis,device const float2* factors,device const float* w,
    device packed_float3* forces,device const packed_float3* dr,device const packed_float3* dk,
    uint id [[thread_position_in_grid]]) {
    uint i=id/32,lane=id%32;
    float3 g=0;
    for(int k=lane;k<p.j;k+=32) {
        float2 e=phase(-kv[k].xyz,pos[i],-float3(dk[k]),dr[i]);
        float dot_k=0;
        for(int c=0;c<p.c;++c) {
            float2 z=0;
            for(int lm=0;lm<4;++lm) for(int s=0;s<p.i;++s)
                z+=basis[(4*k+lm)*p.i+s].xy*w[((4*i+lm)*p.c+c)*p.i+s];
            float2 a=factors[4*(k*p.c+c)];
            dot_k+=dot(float2(-a.y,a.x),cmul(e,z));
        }
        g+=kv[k].xyz*(kv[k].w*dot_k);
    }
    g=simd_sum(g);
    if(!lane) forces[i]=packed_float3(float3(forces[i])+p.a*g);
}
kernel void field_virial(constant P& p,device const float4* kv,device const float2* x,
    device const float2* y,device float* vir,uint k [[thread_position_in_grid]]) {
    float3 v=kv[k].xyz,d=0;
    float inv=kv[k].w,en=0;
    for(int c=0;c<p.c;++c) {
        uint j=4*(k*p.c+c);
        float value=dot(x[j],y[j]);
        en+=value;
        for(int a=0;a<3;++a) d[a]+=dot(x[j+1+a],y[j])+dot(x[j],y[j+1+a]);
    }
    d=p.a*inv*(d-2.f*inv*en*v);
    for(int a=0;a<3;++a) vir[6*k+a]+=d[a]*v[a]+p.a*inv*en;
    vir[6*k+3]+=.5f*(d.x*v.y+d.y*v.x);
    vir[6*k+4]+=.5f*(d.x*v.z+d.z*v.x);
    vir[6*k+5]+=.5f*(d.y*v.z+d.z*v.y);
}
)metal";

// A thread owns one (atom,channel). Emit literal subscripts so the compiler
// can discard each polynomial intermediate at its last use. Only the operands
// in the product rule need to survive across the forward/reverse boundary.
struct PolarPolynomial {
    using Triples = std::vector<std::array<int, 3>>;
    std::string forward, reverse;
    int saved = 0;
    Buffer values;

    void specialize(TensorShaders& shaders, int count, const Triples& tree, const Triples& spec) {
        std::ostringstream f, r;
        f.imbue(std::locale::classic());
        r.imbue(std::locale::classic());
        f << R"metal((constant P& p, device const float2* x,device float2* y,device float* saved,
            device const float2* coeff,device const float2* w,uint id [[thread_position_in_grid]]) {
        uint c=p.c,k=id%c,i=id/c,xi=16*i*c+k,yi=4*i*c+k;
)metal";
        r << R"metal((constant P& p, device float* dx,device const float* dy,device const float* saved,
            device const float* coeff,device const float* w,uint id [[thread_position_in_grid]]) {
        uint c=p.c,k=id%c,i=id/c,xi=16*i*c+k,yi=4*i*c+k;
)metal";
        f << "float2 b[" << count << "]={},z[4]={};\n";
        r << "float db[" << count << "]={};\n";
        for (int j = 0; j < 16; ++j)
            f << "b[" << j << "]=x[xi+" << j << "*c];\n";
        for (size_t t = 0; t < tree.size(); ++t) {
            auto [o, a, b] = tree[t];
            if (std::min({o, a, b}) < 0 || std::max({o, a, b}) >= count) fail("invalid PolarMACE tree index");
            saved = std::max({saved, a + 1, b + 1});
            f << "b[" << o << "]=plus2(b[" << o << "],times2(coeff[" << t << "],times2(b[" << a << "],b[" << b
              << "])));\n";
        }
        for (size_t t = 0; t < spec.size(); ++t) {
            auto [o, q, n] = spec[t];
            if (o < 0 || q < 0 || n < 0 || n > 4 - o || n > count - q) fail("invalid PolarMACE output index");
            for (int j = 0; j < n; ++j) {
                f << "z[" << o + j << "]=plus2(z[" << o + j << "],times2(w[" << t << "*c+k],b[" << q + j << "]));\n";
                r << "db[" << q + j << "]+=w[" << t << "*c+k]*dy[yi+" << o + j << "*c];\n";
            }
        }
        for (int j = 0; j < 4; ++j)
            f << "y[yi+" << j << "*c]=z[" << j << "];\n";
        f << "uint base=i*" << saved << "*c+k;\n";
        r << "uint base=i*" << saved << "*c+k;\n";
        for (int j = 0; j < saved; ++j)
            f << "saved[base+" << j << "*c]=b[" << j << "].x;\n";
        for (int t = int(tree.size()) - 1; t >= 0; --t) {
            auto [o, a, b] = tree[t];
            r << "{float d=coeff[" << t << "]*db[" << o << "];\n"
              << "db[" << a << "]+=d*saved[base+" << b << "*c];\n"
              << "db[" << b << "]+=d*saved[base+" << a << "*c];}\n";
        }
        for (int j = 0; j < 16; ++j)
            r << "dx[xi+" << j << "*c]+=db[" << j << "];\n";
        forward = shaders.add("contract_", f.str() + "}\n");
        reverse = shaders.add("contract_grad_", r.str() + "}\n");
    }
};

// Polar paths read the same four input components. Generate fixed offsets
// for their angular couplings so the compiler can keep the output rows in
// registers. Retain the split coefficients and the original summation order.
inline std::vector<TensorProduct::Group> polar_forward(const TensorProduct& tp, TensorShaders& shaders) {
    std::vector<TensorProduct::Group> groups;
    for (size_t first = 0; first < tp.paths.size(); first += 2) {
        const auto& input = tp.paths[first];
        size_t last = std::min(first + 2, tp.paths.size());
        int rows = 0;
        for (size_t j = first; j < last; ++j)
            rows += tp.paths[j].rows;
        int width = ((input.channels + 31) / 32) * 32;
        std::ostringstream s;
        s.imbue(std::locale::classic());
        s << R"metal((constant TPParams& p, device const int* start,device const int4* edges,
    device const float2* loc,device const float2* Y,device const float2* radial,
    device const float2* X,device float2* phi,device const float2* cg,
    uint id [[thread_position_in_grid]]) {
)metal";
        s << "    constexpr uint W=" << width << ", C=" << input.channels << ";\n"
          << "    uint i=id/W, k=id%W; if(k>=C) return;\n"
          << "    float2 z[" << rows << "]={};\n"
          << "    for(int e=start[i];e<start[i+1];++e) {\n"
          << "        int4 edge=edges[e]; uint y=e*p.ny;\n"
          << "        uint x=edge.y*" << input.xstride << "+k;\n";
        rows = 0;
        for (size_t j = first; j < last; ++j) {
            const auto& a = tp.paths[j];
            s << "        {float2 r=cubic2(radial+4*radial_index(p,edge," << a.weight << "+k),loc[e]);\n";
            for (int t = a.begin; t < a.end; ++t) {
                auto c = tp.terms[t];
                int u = rows + c.out;
                s << "         {float2 v=times2(r,X[x+" << c.x * a.channels << "]), w=times2(Y[y+" << c.y << "],cg["
                  << t << "]);\n"
                  << "         z[" << u << "]=plus2(z[" << u << "],times2(v,w));}\n";
            }
            s << "        }\n";
            rows += a.rows;
        }
        s << "    }\n";
        rows = 0;
        for (size_t j = first; j < last; ++j) {
            const auto& a = tp.paths[j];
            for (int m = 0; m < a.rows; ++m)
                s << "    phi[i*" << a.stride << "+" << a.column + m * a.step << "+k]=z[" << rows + m << "];\n";
            rows += a.rows;
        }
        s << "}\n";
        groups.push_back({shaders.add("polar_forward_", s.str()), width});
    }
    return groups;
}
} // namespace symmetrix_metal
