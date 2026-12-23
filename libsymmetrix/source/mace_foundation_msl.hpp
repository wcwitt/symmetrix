#pragma once

// Runtime Metal source for a validated foundation preset. The C++ preset is the
// single source of the CG coefficients, polynomial trees and their derivatives.
#include "mace_foundation.hpp"
#include <iomanip>
#include <locale>
#include <sstream>

namespace {
constexpr const char* metal_prelude = R"MSL(
#include <metal_stdlib>
using namespace metal;
struct Params { int N, T, K; float inv_h; int parts, layer; };
struct Location { int knot; float t; };

inline uint row(uint lm, uint i, uint n) {
    uint l = lm < 1 ? 0 : lm < 4 ? 1 : lm < 9 ? 2 : 3;
    return n*l*l + i*(2*l+1) + lm - l*l;
}
// Gated projections pack three additional gates beside each scalar row.
inline uint feature_row(uint lm, uint i, uint n) {
    if (!GATED) return row(lm,i,n);
    if (!lm) return 4*i;
    if (lm>=16) return 4*i+lm-15;
    return 3*n+row(lm,i,n);
}
inline float spline(device const float* p, int stride, float t) {
    return p[0]+t*(p[stride]+t*(p[2*stride]+t*p[3*stride]));
}
inline float deriv(device const float* p, int stride, float t) {
    return p[stride]+t*(2*p[2*stride]+t*3*p[3*stride]);
}
inline void harmonics(float3 u, thread float* s) {
    float x=u.x, y=u.y, z=u.z, xx=x*x, yy=y*y, zz=z*z, r2=xx+yy+zz, f=5*zz-r2;
    s[0]=1; s[1]=y; s[2]=z; s[3]=x;
    s[4]=x*y; s[5]=y*z; s[6]=3*zz-r2; s[7]=x*z; s[8]=xx-yy;
    s[9]=y*(3*xx-yy); s[10]=x*y*z; s[11]=y*f; s[12]=z*(5*zz-3*r2);
    s[13]=x*f; s[14]=z*(xx-yy); s[15]=x*(xx-3*yy);
}
)MSL";

void emit_geometry(std::ostream& out) {
    out << "constant float normY[16]={";
    for (int i = 0; i < 16; ++i)
        out << float(sh_norm(i)) << "f,";
    out << R"MSL(};
// Geometry follows Symmetrix's internal (z,x,y) order. Project the angular
// derivative onto the tangent plane and restore Cartesian force order.
inline float3 force(float4 geom, thread float* s, thread float* ds, float dr) {
    float3 g=0;
)MSL";
    for (auto t : grad_terms)
        out << "g[" << t.d << "]+=" << t.c << "*s[" << t.mp << "]*ds[" << t.lm << "];\n";
    out << R"MSL(
    float3 u=geom.xyz;
    float3 v = -(dr*u + (g-u*dot(g,u))/geom.w);
    return v.yzx;
}

// One SIMD group per atom. Store A/s for the contraction trees.
kernel void density_forward(constant Params& p, device const int* start, device const int2* pair,
        device const Location* loc, device const float* rho, device float4* x,
        device float* inv, uint id [[thread_position_in_grid]]) {
    uint i=id/32, lane=id%32;
    float sum=0;
    for (int e=start[i]+int(lane); e<start[i+1]; e+=32)
        sum+=spline(rho+4*(pair[e].y*p.K+loc[e].knot),1,loc[e].t);
    float u=1.f/(1.f+simd_sum(sum));
    if (!lane) inv[i]=u;
    for (uint lm=0;lm<ROWS;++lm)
        for (uint k=lane;k<CN/4;k+=32) x[(CN/4)*feature_row(lm,i,p.N)+k]*=u;
}

// For Y=A/s, dE/dA=(dE/dY)/s and -dE/ds=dot(Y,dE/dA).
kernel void density_adjoint(constant Params& p, device const float4* x, device float4* grad,
        device const float* inv, device float* neg_ds, uint id [[thread_position_in_grid]]) {
    uint i=id/32, lane=id%32;
    float total=0;
    for (uint lm=0;lm<ROWS;++lm) for (uint k=lane;k<CN/4;k+=32) {
        uint j=(CN/4)*feature_row(lm,i,p.N)+k;
        float4 g=grad[j]*inv[i];
        total+=dot(g,x[j]);
        grad[j]=g;
    }
    total=simd_sum(total);
    if (!lane) neg_ds[i]=total;
}

// options = [density0, density1, ZBL cutoff power or zero, four ZBL coefficients].
// Count half the pair energy and force on each directed edge.
kernel void edge_terms(constant Params& p, device const int* start, device const int2* pair,
        device const float4* geom, device const Location* loc, device const float* options,
        device const float* zbl, device const float* rho0, device const float* rho1,
        device const float* ds0, device const float* ds1, device packed_float3* forces,
        device float* energy, uint id [[thread_position_in_grid]]) {
    uint i=id/32, lane=id%32;
    float en=0;
    for (int e=start[i]+int(lane); e<start[i+1]; e+=32) {
        int b=pair[e].y, k=4*(b*p.K+loc[e].knot);
        float f=0, t=loc[e].t, r=geom[e].w;
        if (options[0]>0) f+=ds0[i]*deriv(rho0+k,1,t);
        if (options[1]>0) f+=ds1[i]*deriv(rho1+k,1,t);
        f*=p.inv_h;
        float m=options[2];
        if (m>0 && r<zbl[3*b+1]) {
            float ia=1.f/zbl[3*b], rc=zbl[3*b+1], pref=.5f*zbl[3*b+2]/r;
            float4 ex=float4(-3.2f,-.9423f,-.4028f,-.2016f)*ia;
            float4 v=exp(ex*r)*float4(options[3], options[4], options[5], options[6]);
            float phi=dot(v,float4(1)), dphi=dot(v,ex);
            float u=r/rc, um=pow(u,m-1);
            float env=1.f+um*u*(-.5f*(m+1)*(m+2)+u*(m*(m+2)-.5f*m*(m+1)*u));
            float denv=-.5f*m*(m+1)*(m+2)*um*(1-u)*(1-u)/rc;
            en+=pref*phi*env;
            f-=pref*((dphi-phi/r)*env+phi*denv);
        }
        forces[e]=packed_float3(float3(forces[e])+f*geom[e].yzx);
    }
    en=simd_sum(en);
    if (!lane) energy[i]+=en;
}


// Gate inputs are normalized before adding the residual. The first layer
// uses species biases, the second a projection of the sender features.
kernel void gate_forward(constant Params& p, device const int* elem, device const float* a,
                         device const float* b, device float* tg, uint id [[thread_position_in_grid]]) {
    uint i=id/CN, k=id%CN, base=4*(p.layer ? i : uint(elem[i]))*CN+k;
    float s=a[4*i*CN+k]+b[base];
    tg[id]=s/(1.f+exp(-s));
    for (uint l=1;l<=3;++l) {
        float z=a[(4*i+l)*CN+k]+b[base+l*CN];
        float sig=1.f/(1.f+exp(-z));
        for (uint lm=l*l;lm<(l+1)*(l+1);++lm) {
            uint j=feature_row(lm,i,p.N)*CN+k;
            float v=a[j];
            if (p.layer && lm<LM) v+=b[j];
            tg[row(lm,i,p.N)*CN+k]=v*sig;
        }
    }
}

kernel void gate_adjoint(constant Params& p, device const int* elem, device const float* a,
                         device const float* b, device const float* dtg,
                         device float* da, uint id [[thread_position_in_grid]]) {
    uint i=id/CN, k=id%CN, base=4*(p.layer ? i : uint(elem[i]))*CN+k;
    float s=a[4*i*CN+k]+b[base];
    float u=1.f/(1.f+exp(-s));
    da[4*i*CN+k]=dtg[id]*u*(1.f+s*(1.f-u));
    for (uint l=1;l<=3;++l) {
        float z=a[(4*i+l)*CN+k]+b[base+l*CN];
        float sig=1.f/(1.f+exp(-z)), total=0;
        for (uint lm=l*l;lm<(l+1)*(l+1);++lm) {
            uint j=feature_row(lm,i,p.N)*CN+k;
            float v=a[j], g=dtg[row(lm,i,p.N)*CN+k];
            if (p.layer && lm<LM) v+=b[j];
            da[j]=g*sig;
            total+=g*v;
        }
        da[(4*i+l)*CN+k]=total*sig*(1.f-sig);
    }
}

kernel void phi0(constant Params& p, device const int* elem, device const int* seg,
                 device const float4* geom, device const Location* loc, device const float* basis,
                 device float* dst, uint id [[thread_position_in_grid]]) {
    uint i=id/(NB*p.T), b=id/NB%p.T, f=id%NB;
    uint range=i*(p.T+1)+b;
    device const float* tab=basis+ulong(elem[i]*p.T+b)*p.K*(4*NB)+f;
    float sum[16]={};
    for(int e=seg[range]; e<seg[range+1]; ++e) {
        float s[16];
        harmonics(geom[e].xyz,s);
        float v=spline(tab+loc[e].knot*(4*NB),NB,loc[e].t);
        for(uint j=0;j<16;++j) sum[j]+=normY[j]*s[j]*v;
    }
    for(uint j=0;j<16;++j) dst[(row(j,i,p.N)*p.T+b)*NB+f]=sum[j];
}

// One SIMD group per receiver/species. The basis slabs reuse the 16
// upstream gradients over all neighbours of that species.
kernel void rev0(constant Params& p, device const int* elem, device const int* seg,
                 device const float4* geom, device const Location* loc, device const float* basis,
                 device const float* adj, device const packed_float3* partial,
                 device packed_float3* forces, uint id [[thread_position_in_grid]]) {
    uint i=id/(32*p.T), b=id/32%p.T, lane=id%32, range=i*(p.T+1)+b;
    device const float* tab=basis+ulong(elem[i]*p.T+b)*p.K*(4*NB)+lane;
    float g[NB/32][16];
    for(uint j=0;j<16;++j) {
        uint a=(row(j,i,p.N)*p.T+b)*NB+lane;
        for(uint b0=0;b0<NB/32;++b0) g[b0][j]=normY[j]*adj[a+32*b0];
    }
    for(int e=seg[range]; e<seg[range+1]; ++e) {
        float s[16], ds[16]={}, dr=0;
        float4 r=geom[e];
        harmonics(r.xyz,s);
        for(uint b0=0;b0<NB/32;++b0) {
            device const float* q=tab+loc[e].knot*(4*NB)+32*b0;
            float v=spline(q,NB,loc[e].t), proj=0;
            for(uint j=0;j<16;++j) { proj+=g[b0][j]*s[j]; ds[j]+=g[b0][j]*v; }
            dr+=deriv(q,NB,loc[e].t)*proj;
        }
        float3 f=simd_sum(force(r,s,ds,dr*p.inv_h));
        if(lane==0) {
            for(uint k=0;k<C/32;++k) f+=float3(partial[(C/32)*e+k]);
            forces[e]=packed_float3(f);
        }
    }
}

kernel void bias(constant Params& p, device const int* elem, device const float* b,
                 device float* h, uint id [[thread_position_in_grid]]) {
    h[id]+=b[elem[id/C]*C+id%C];
}

// One SIMD group per atom. Each lane owns CN/32 channels. The reduction
// stays inside the SIMD group even for the 96- and 224-channel presets.
kernel void readout(constant Params& p, device const int* elem, device const float* m0,
                    device const float* m1, device const float* wh, device const float* wm,
                    device const float* bias2, device const float* w1, device const float* w2,
                    device float* energy, device float* g0, device float* g1, constant float& scale,
                    uint id [[thread_position_in_grid]]) {
    uint i=id/32, a=elem[i], lane=id%32;
    float x[CN/32], y[CN/32], gx[CN/32], gy[CN/32]={};
    float total=0;
    for (uint j=0;j<CN/32;++j) {
        uint k=32*j+lane;
        x[j]=m0[i*CN+k];
        y[j]=m1[i*CN+k];
        gx[j]=w1[k];
        total+=x[j]*gx[j];
    }
    float en=simd_sum(total);
    for(uint h=0;h<16;++h) {
        float u[CN/32], v[CN/32], sum=0;
        for (uint j=0;j<CN/32;++j) {
            uint k=32*j+lane;
            u[j]=wh[(a*16+h)*CN+k];
            v[j]=wm[h*CN+k];
            sum+=x[j]*u[j]+y[j]*v[j];
        }
        float z=bias2[a*16+h]+simd_sum(sum);
        float sig=1.f/(1.f+exp(-z));
        float dz=w2[h]*scale*sig;
        en+=dz*z;
        dz*=1+z*(1-sig);
        for (uint j=0;j<CN/32;++j) {
            gx[j]+=dz*u[j];
            gy[j]+=dz*v[j];
        }
    }
    if(lane==0) energy[i]=en;
    for (uint j=0;j<CN/32;++j) {
        uint k=32*j+lane;
        g0[i*CN+k]=gx[j];
        g1[i*CN+k]=gy[j];
    }
}
)MSL";
}

template<class Table, int Channels> void emit_contraction(std::ostream& o, int layer, int outputs, bool reverse) {
    o << "kernel void " << (reverse ? "adj" : "tree") << layer << R"MSL((
    constant Params& p, device const int* elem, device const float* input,
    device const float* weights, device float* result,
)MSL";
    if (reverse) o << "device const float* grad, device const float* scalar,\n";
    o << "uint id [[thread_position_in_grid]]) {\n"
      << "uint i=id/CN, k=id%CN, a=elem[i];\n"
      << "float v[" << Table::num_values << "]={};\n"
      << "device const float* w=weights+a*" << Table::num_m * Channels << "+k;\n"
      << "for(uint j=0;j<16;++j) v[j]=input[row(j,i,p.N)*CN+k];\n";
    for (auto t : Table::b)
        o << "v[" << t.q << "]+=" << float(t.c) << "f*v[" << t.a << "]*v[" << t.b << "];\n";
    int count = outputs;
    o << "float g[" << Table::num_values << "]={};\n";
    for (int e = 0; e < Table::num_m; ++e) {
        auto t = Table::m[e];
        for (int j = 0; j < t.n; ++j) {
            if (reverse) {
                o << "g[" << t.q + j << "]+=w[" << e * Channels << "]*(grad[row(" << t.o + j << ",i,p.N)*CN+k]";
                if (!layer && t.o + j == 0) o << "+scalar[id]";
                o << ");\n";
            } else {
                o << "g[" << t.o + j << "]+=w[" << e * Channels << "]*v[" << t.q + j << "];\n";
            }
        }
    }
    if (reverse) {
        for (int e = Table::num_b - 1; e >= 0; --e) {
            auto t = Table::b[e];
            o << "{float d=" << float(t.c) << "f*g[" << t.q << "];g[" << t.a << "]+=d*v[" << t.b << "];g[" << t.b
              << "]+=d*v[" << t.a << "];}\n";
        }
        count = 16;
    }
    o << "for(uint j=0;j<" << count << ";++j) result[row(j,i,p.N)*CN+k]=g[j];\n}\n";
}

// A lane owns one channel. In reverse, traverse the transpose once per
// group of paths. Each SIMD group owns one partial force for every edge it
// visits and each lane owns its sender gradient. Successive dispatches add
// to these same slots, with no atomics or edge-by-channel workspace.
// Limit the live receiver adjoints and angular terms to avoid register spills.
template<class Sh> constexpr int reverse_width = Sh::L_max == 2 ? 3 : 4;
template<class Sh> constexpr int reverse_groups(bool factored) {
    return factored && Sh::L_max == 1 ? 2 : (Sh::num_paths + reverse_width<Sh> - 1) / reverse_width<Sh>;
}

enum class Pass { Forward, Receiver, Sender, Fused };
template<class Sh> void emit_convolution(std::ostream& o, Pass pass, int group = 0, bool factored = false) {
    const bool fwd = pass == Pass::Forward, fused = pass == Pass::Fused;
    const bool send = pass == Pass::Sender || fused;
    const bool force = pass == Pass::Receiver || fused;
    const std::string name = fused ? "reverse" + std::to_string(group) : fwd ? "phi1" : send ? "sender" : "receiver";
    o << "kernel void " << name << R"MSL((
    constant Params& p, device const int* start, device const int2* pair,
    device const float4* geom, device const Location* loc, device const float* table,
    device const float* h, device float* phi, device float* gh, device packed_float3* partial,
    device const int2* transpose, uint id [[thread_position_in_grid]]) {
    uint i=id/C, k=id%C;
    float z[LME]={}, dh[LM]={}, x[LM];
)MSL";
    auto phi_index = [&](int j, const char* node) {
        int l = 0;
        while (j >= Sh::lme_offset(l + 1))
            ++l;
        o << "phi[(" << Sh::lme_offset(l) << "*p.N+" << (2 * l + 1) * Sh::num_e(l) << "*" << node << "+"
          << j - Sh::lme_offset(l) << ")*C+k]";
    };
    auto load_grad = [&](const char* node) {
        for (int j = 0; j < Sh::num_lme; ++j) {
            o << "z[" << j << "]=";
            phi_index(j, node);
            o << ";\n";
        }
    };
    if (fused) o << "for(uint j=0;j<LM;++j) x[j]=h[row(j,i,p.N)*C+k];\n";
    if (!fwd && !send) {
        // Independent receiver partitions own disjoint edges, so no extra reduction is needed.
        o << "uint part=i%p.parts; i/=p.parts;\n";
        load_grad("i");
        o << "for(int q=start[i]+part;q<start[i+1];q+=p.parts) {\n";
    } else {
        o << "for(int q=start[i];q<start[i+1];++q) {\n";
    }
    if (send) {
        o << "int e=transpose[q].x, n=transpose[q].y;\n";
        load_grad("n");
    } else {
        o << "int e=q, n=pair[q].x;\nfor(uint j=0;j<LM;++j) x[j]=h[row(j,n,p.N)*C+k];\n";
    }
    o << R"MSL(
        float s[16], ds[16]={}, dr=0;
        float4 r=geom[e];
        harmonics(r.xyz,s);
        float t=loc[e].t;
        device const float* tab=table+(ulong(pair[e].y)*p.K+loc[e].knot)*(4*F);
)MSL";
    for (int path = 0; path < Sh::num_paths; ++path) {
        // For L=1 the ten paths split into two balanced groups by the
        // parity of the edge harmonic. Each needs derivatives for only
        // two degrees, reducing the sender graph traversal count to two.
        if (fused) {
            int part = factored && Sh::L_max == 1 ? path_l1<Sh>(path) % 2 : path / reverse_width<Sh>;
            if (part != group) continue;
        }
        if constexpr (Sh::L_max == 2)
            o << "{float4 q=reinterpret_cast<device const float4*>(tab)[" << Sh::C * path
              << "+k]; float w=q.x+t*(q.y+t*(q.z+t*q.w)),dw=0;\n";
        else
            o << "{float w=spline(tab+k+" << Sh::C * path << ",F,t), dw=0;\n";
        // Project the receiver adjoint once per input component. Both
        // dH and the radial derivative use this same contraction.
        if (factored) o << "float cp[LM]={};\n";
        for (auto a : Sh::terms) {
            if (a.path != path) continue;
            float c = float(a.cg * sh_norm(a.lm1));
            if (fwd)
                o << "z[" << a.lme << "]+=" << c << "f*s[" << a.lm1 << "]*x[" << a.lm2 << "]*w;\n";
            else if (factored)
                o << "{float u=" << c << "f*z[" << a.lme << "];cp[" << a.lm2 << "]=fma(u,s[" << a.lm1 << "],cp["
                  << a.lm2 << "]);ds[" << a.lm1 << "]=fma(u,x[" << a.lm2 << "]*w,ds[" << a.lm1 << "]);}\n";
            else if (fused)
                o << "{float u=" << c << "f*z[" << a.lme << "],v=u*x[" << a.lm2 << "];dw+=v*s[" << a.lm1 << "];ds["
                  << a.lm1 << "]+=v*w;dh[" << a.lm2 << "]+=u*s[" << a.lm1 << "]*w;}\n";
            else if (send)
                o << "dh[" << a.lm2 << "]+=" << c << "f*s[" << a.lm1 << "]*z[" << a.lme << "]*w;\n";
            else
                o << "{float v=" << c << "f*x[" << a.lm2 << "]*z[" << a.lme << "];dw+=v*s[" << a.lm1 << "];ds[" << a.lm1
                  << "]+=v*w;}\n";
        }
        if (factored) {
            const int l = path_l2<Sh>(path);
            for (int j = l * l; j < (l + 1) * (l + 1); ++j)
                o << "dw=fma(cp[" << j << "],x[" << j << "],dw);dh[" << j << "]=fma(cp[" << j << "],w,dh[" << j
                  << "]);\n";
        }
        if (force) {
            if constexpr (Sh::L_max == 2)
                o << "dr+=dw*(q.y+t*(2*q.z+t*3*q.w));\n";
            else
                o << "dr+=dw*deriv(tab+k+" << Sh::C * path << ",F,t);\n";
        }
        o << "}\n";
    }
    if (force) {
        o << "float3 v=simd_sum(force(r,s,ds,dr*p.inv_h));\n"
          << "if(k%32==0){uint pos=e*(C/32)+k/32;\n";
        if (group) o << "v+=float3(partial[pos]);\n";
        o << "partial[pos]=packed_float3(v);}\n";
    }
    o << "}\n";
    if (fwd)
        for (int j = 0; j < Sh::num_lme; ++j) {
            phi_index(j, "i");
            o << "=z[" << j << "];\n";
        }
    if (send) o << "for(uint j=0;j<LM;++j) gh[row(j,i,p.N)*C+k]" << ((Sh::gated || group) ? "+=" : "=") << "dh[j];\n";
    o << "}\n";
}

template<class Sh> std::string metal_source(int nb, bool split, bool factored) {
    static_assert(Sh::C % 32 == 0 && Sh::CN % 32 == 0);
    std::ostringstream o;
    o.imbue(std::locale::classic());
    o << "enum : unsigned { C=" << Sh::C << ", CN=" << Sh::CN << ", LM=" << Sh::num_LM << ", LME=" << Sh::num_lme
      << ", F=" << Sh::num_paths * Sh::C << ", NB=" << nb << ", GATED=" << int(Sh::gated)
      << ", ROWS=" << (Sh::gated ? 19 : 16) << " };\n";
    o << std::scientific << std::setprecision(9) << metal_prelude;
    emit_geometry(o);
    for (bool reverse : {false, true}) {
        emit_contraction<Sh, Sh::CN>(o, 0, Sh::num_LM, reverse);
        emit_contraction<Tables<0>, Sh::CN>(o, 1, 1, reverse);
    }
    emit_convolution<Sh>(o, Pass::Forward);
    if (split) {
        emit_convolution<Sh>(o, Pass::Receiver);
        emit_convolution<Sh>(o, Pass::Sender);
    } else {
        for (int j = 0; j < reverse_groups<Sh>(factored); ++j)
            emit_convolution<Sh>(o, Pass::Fused, j, factored);
    }
    return o.str();
}
} // namespace
