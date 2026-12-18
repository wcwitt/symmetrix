#pragma once
#include "metal_runtime.hpp"
#include <array>
#include <iomanip>
#include <locale>
#include <sstream>
#include <span>

// Sparse radial tensor product shared by NequIP and the PolarMACE second layer.
// The host supplies FP64-derived spline locations and spherical harmonics with
// Cartesian derivatives. A path owns disjoint columns of the output projection.
namespace symmetrix_metal {
struct PathSpec {
    int channels, weight, xbase, xstride, nx, base, stride, column, step, rows, begin, end;
};
struct Coupling {
    int x, y, out;
    float c;
};
struct TPParams {
    int n, nf, ny, knots, first, stripes;
    float inv_h;
};

constexpr const char* tensor_source = R"metal(
#include <metal_stdlib>
using namespace metal;
#ifdef TP_COMPENSATED
// Kahan summation requires the safe math mode set by the Metal context.
inline void tp_add(thread float& sum,thread float& correction,float term) {
    float v=term-correction,next=sum+v;
    correction=(next-sum)-v;
    sum=next;
}
#endif
struct PathSpec {
    int channels, weight, xbase, xstride, nx, base, stride, column, step, rows, begin, end;
};
struct Coupling { int x, y, out; float c; };
struct TPParams { int n, nf, ny, knots, first, stripes; float inv_h; };
inline float eval_r(float4 q,float t) {return q.x+t*(q.y+t*(q.z+t*q.w));}
inline float eval_dr(float4 q,float t) {return q.y+t*(2*q.z+3*t*q.w);}
inline uint radial_index(constant TPParams& p,int4 e,uint f) {
    return (uint(e.z)+uint(e.w)*p.knots)*p.nf+f;
}
kernel void tensor_forward(constant TPParams& p, device const PathSpec* paths,
    device const Coupling* terms,device const int* owner,device const int* start,
    device const int4* edges,device const float4* geom,device const float4* Y,
    device const float4* radial,device const float* X,device float* phi,
    uint id [[thread_position_in_grid]]) {
    uint i=id/p.nf, f=id%p.nf;
    PathSpec a=paths[owner[f]];
    uint k=f-a.weight;
    float sum[9]={};
#ifdef TP_COMPENSATED
    float correction[9]={};
#endif
    for(int e=start[i];e<start[i+1];++e) {
        int4 edge=edges[e];
        float r=eval_r(radial[radial_index(p,edge,f)],geom[e].w);
        uint x=a.xbase*p.n+edge.y*a.xstride+k;
        for(int t=a.begin;t<a.end;++t) {
            Coupling c=terms[t];
            float v=p.first ? 1.f : X[x+c.x*a.channels];
#ifdef TP_COMPENSATED
            tp_add(sum[c.out],correction[c.out],r*v*(Y[e*p.ny+c.y].w*c.c));
#else
            sum[c.out]+=r*v*(Y[e*p.ny+c.y].w*c.c);
#endif
        }
    }
    uint o=a.base*p.n+i*a.stride+a.column+k;
    for(int m=0;m<a.rows;++m) phi[o+m*a.step]=sum[m];
}
// One SIMD group per directed edge. Fold the radial and angular derivatives
// into an edge force without allocating an edge-by-channel gradient tensor.
kernel void tensor_force(constant TPParams& p, device const PathSpec* paths,
    device const Coupling* terms,device const int* owner,device const int4* edges,
    device const float4* geom,device const float4* Y,device const float4* radial,
    device const float* X,device const float* adj,device packed_float3* forces,
    uint id [[thread_position_in_grid]]) {
    uint e=id/32,lane=id%32;
    int4 edge=edges[e];
    float4 g=geom[e];
    float3 acc=0;
    for(uint f=lane; f<uint(p.nf); f+=32) {
        PathSpec a=paths[owner[f]];
        uint k=f-a.weight, x=a.xbase*p.n+edge.y*a.xstride+k;
        uint o=a.base*p.n+edge.x*a.stride+a.column+k;
        float4 q=radial[radial_index(p,edge,f)];
        float4 b=0;
        for(int t=a.begin;t<a.end;++t) {
            Coupling c=terms[t];
            float v=p.first ? 1.f : X[x+c.x*a.channels];
            b+=Y[e*p.ny+c.y]*(v*c.c*adj[o+c.out*a.step]);
        }
        acc-=b.xyz*eval_r(q,g.w)+g.xyz*(p.inv_h*eval_dr(q,g.w)*b.w);
    }
    acc=simd_sum(acc);
    if(!lane) forces[e]=packed_float3(float3(forces[e])+acc);
}
// Across the serial input groups, each stripe is owned by one SIMD group.
kernel void combine_forces(constant TPParams& p,device const packed_float3* partial,
    device packed_float3* force, uint e [[thread_position_in_grid]]) {
    float3 f=force[e];
    for(int j=0;j<p.stripes;++j) f+=float3(partial[e*p.stripes+j]);
    force[e]=packed_float3(f);
}
)metal";

struct Graph {
    int n = 0, e = 0, ny = 0;
    Buffer elem, start, edges, geom, Y, offset, transpose, force, partial;
    void allocate(Context& ctx, int nodes, int count, int harmonics) {
        n = nodes;
        e = count;
        ny = harmonics;
        ctx.alloc<int>(elem, n);
        ctx.alloc<int>(start, n + 1);
        ctx.alloc<int>(edges, 4LL * e);
        ctx.alloc(geom, 4LL * e);
        ctx.alloc(Y, 4LL * e * ny);
        ctx.alloc(force, 3LL * e);
        ctx.alloc<int>(offset, n + 1);
        ctx.alloc<int>(transpose, e);
    }
    void invert() {
        auto* off = offset.data<int>();
        auto* j = edges.data<int>();
        std::fill_n(off, n + 1, 0);
        for (int k = 0; k < e; ++k)
            ++off[j[4 * k + 1] + 1];
        for (int i = 1; i <= n; ++i)
            off[i] += off[i - 1];
        std::vector<int> cursor(off, off + n);
        for (int k = 0; k < e; ++k)
            transpose.data<int>()[cursor[j[4 * k + 1]]++] = k;
    }
};
// Generate kernels per group of paths reading the same input
// irrep. Repeated NequIP layers share the compiled function. Only layout
// and angular constants enter the source, never the trained weights.
struct TensorShaders {
    std::map<std::string, std::string> names;
    std::string code;
    std::string add(const char* prefix, const std::string& body) {
        auto [it, inserted] = names.try_emplace(body, prefix + std::to_string(names.size()));
        if (inserted) code += "kernel void " + it->second + body;
        return it->second;
    }
};
struct TensorProduct {
    int nf = 0, knots = 0;
    float inv_h = 1;
    std::vector<PathSpec> paths;
    std::vector<Coupling> terms;
    Buffer path, term, owner, radial;
    struct Group {
        std::string name;
        int width;
    };
    std::vector<Group> forward, reverse;
    int stripes = 0;
    // Each path owns its columns, so groups can write the same projection
    // buffer without atomics. Unroll the couplings but keep the edge order.
    std::string forward_kernel(std::span<const PathSpec> seq, int width, bool compensated) const {
        const auto& input = seq.front();
        int rows = 0;
        for (const auto& a : seq)
            rows += a.rows;
        std::ostringstream s;
        s.imbue(std::locale::classic());
        s << std::scientific << std::setprecision(9);
        s << R"metal((constant TPParams& p, device const int* start, device const int4* edges,
    device const float4* geom, device const float4* Y, device const float4* radial,
    device const float* X, device float* phi, uint id [[thread_position_in_grid]]) {
)metal";
        s << "    constexpr uint W=" << width << ", C=" << input.channels << ";\n"
          << "    uint i=id/W, k=id%W; if(k>=C) return;\n"
          << "    float z[" << rows << "]={};\n";
        if (compensated) s << "    float correction[" << rows << "]={};\n";
        s << "    for(int e=start[i];e<start[i+1];++e) {\n"
          << "        int4 edge=edges[e]; uint y=e*p.ny;\n"
          << "        uint x=" << input.xbase << "*p.n+edge.y*" << input.xstride << "+k;\n";
        rows = 0;
        for (const auto& a : seq) {
            s << "        {float r=eval_r(radial[radial_index(p,edge," << a.weight << "+k)],geom[e].w);\n";
            for (int t = a.begin; t < a.end; ++t) {
                auto c = terms[t];
                if (compensated)
                    s << "         tp_add(z[" << rows + c.out << "],correction[" << rows + c.out << "],";
                else
                    s << "         z[" << rows + c.out << "]+=";
                s << "r*X[x+" << c.x * a.channels << "]*(Y[y+" << c.y << "].w*" << c.c << "f)"
                  << (compensated ? ");\n" : ";\n");
            }
            s << "        }\n";
            rows += a.rows;
        }
        s << "    }\n";
        rows = 0;
        for (const auto& a : seq) {
            for (int m = 0; m < a.rows; ++m)
                s << "    phi[" << a.base << "*p.n+i*" << a.stride << "+" << a.column + m * a.step << "+k]=z["
                  << rows + m << "];\n";
            rows += a.rows;
        }
        s << "}\n";
        return s.str();
    }
    void specialize(TensorShaders& shaders, bool specialize_forward = false, bool compensated = false) {
        std::map<std::tuple<int, int, int, int>, std::vector<PathSpec>> inputs;
        for (const auto& a : paths)
            inputs[{a.xbase, a.xstride, a.nx, a.channels}].push_back(a);
        for (const auto& [input, seq] : inputs) {
            auto [base, stride, nx, channels] = input;
            int width = ((channels + 31) / 32) * 32;
            stripes = std::max(stripes, width / 32);
            for (size_t first = 0; first < seq.size();) {
                std::ostringstream s;
                s.imbue(std::locale::classic());
                s << std::scientific << std::setprecision(9);
                s << R"metal((constant TPParams& p,device const int* start,device const int* transpose,
    device const int4* edges,device const float4* geom,device const float4* Y,
    device const float4* radial,device const float* x,device const float* adj,
    device float* dx,device packed_float3* partial,uint id [[thread_position_in_grid]]) {
)metal";
                s << "    constexpr uint W=" << width << ",C=" << channels << ",R=" << nx << ";\n"
                  << "    uint i=id/W,k=id%W; if(k>=C) return;\n"
                  << "    uint u=" << base << "*p.n+i*" << stride << "+k;\n"
                  << R"metal(
    float h[R], dh[R]={};
    for(uint m=0;m<R;++m) h[m]=x[u+m*C];
    for(int j=start[i];j<start[i+1];++j) {
        int e=transpose[j];
        int4 edge=edges[e];
        float4 g=geom[e], d=0;
        uint y=e*p.ny;
)metal";
                size_t last = first;
                int count = 0;
                // Bound register pressure for high angular degrees. Never
                // split a single path, even when it alone has over 48 terms.
                while (last < seq.size() && last - first < 4) {
                    auto& a = seq[last];
                    if (last > first && count + a.end - a.begin > 48) break;
                    count += a.end - a.begin;
                    ++last;
                    s << "        {uint o=" << a.base << "*p.n+edge.x*" << a.stride << "+" << a.column << "+k;\n"
                      << "        float4 q=radial[radial_index(p,edge," << a.weight << "+k)];\n"
                      << "        float r=eval_r(q,g.w); float4 b=0;\n";
                    for (int t = a.begin; t < a.end; ++t) {
                        auto c = terms[t];
                        s << "        {float v=" << c.c << "f*adj[o+" << c.out * a.step << "]; "
                          << "float4 a=Y[y+" << c.y << "]; b+=a*(v*h[" << c.x << "]); "
                          << "dh[" << c.x << "]+=r*a.w*v;}\n";
                    }
                    s << "        d+=float4(b.xyz*r,b.w*eval_dr(q,g.w));}\n";
                }
                s << R"metal(
        float3 f=simd_sum(d.xyz+g.xyz*(p.inv_h*d.w));
        if(k%32==0) {
            uint pos=e*p.stripes+k/32;
            partial[pos]=packed_float3(float3(partial[pos])-f);
        }
    }
    for(uint m=0;m<R;++m) dx[u+m*C]+=dh[m];
}
)metal";
                reverse.push_back({shaders.add("reverse_", s.str()), width});
                if (specialize_forward) {
                    auto paths = std::span(seq).subspan(first, last - first);
                    forward.push_back({shaders.add("forward_", forward_kernel(paths, width, compensated)), width});
                }
                first = last;
            }
        }
    }
    void pack(Context& ctx, int ny) {
        std::vector<int> ids(nf, -1);
        for (int l = 0; l < int(paths.size()); ++l) {
            auto& a = paths[l];
            if (a.nx < 1 || a.nx > 9 || a.rows < 1 || a.rows > 9 || a.channels < 1 || a.weight < 0 ||
                a.weight > nf - a.channels)
                fail("unsupported tensor-product path");
            for (int k = 0; k < a.channels; ++k) {
                if (ids[a.weight + k] != -1) fail("overlapping radial functions");
                ids[a.weight + k] = l;
            }
            for (int j = a.begin; j < a.end; ++j) {
                auto t = terms.at(j);
                if (t.x < 0 || t.x >= a.nx || t.out < 0 || t.out >= a.rows || t.y < 0 || t.y >= ny)
                    fail("invalid angular coupling");
            }
        }
        if (std::find(ids.begin(), ids.end(), -1) != ids.end()) fail("missing radial function");
        ctx.upload<PathSpec>(path, paths);
        ctx.upload<Coupling>(term, terms);
        ctx.upload<int>(owner, ids);
    }
    void dispatch(Context& c, Graph& g, const Buffer& x, Buffer& phi, Buffer* dx = nullptr, bool first = false) {
        TPParams p{g.n, nf, g.ny, knots, int(first), 0, inv_h};
        if (!dx) {
            if (forward.empty()) {
                c.kernel("tensor_forward", size_t(g.n) * nf, p,
                         {&path, &term, &owner, &g.start, &g.edges, &g.geom, &g.Y, &radial, &x, &phi});
            } else {
                for (const auto& group : forward)
                    c.kernel(group.name.c_str(), size_t(g.n) * group.width, p,
                             {&g.start, &g.edges, &g.geom, &g.Y, &radial, &x, &phi});
            }
            return;
        }
        c.boundary("gpu_other_s");
        if (first) {
            c.kernel("tensor_force", size_t(g.e) * 32, p,
                     {&path, &term, &owner, &g.edges, &g.geom, &g.Y, &radial, &x, &phi, &g.force});
            c.boundary("gpu_reverse_first_force_s");
            return;
        }
        if (reverse.empty() || size_t(g.e) * stripes > UINT32_MAX) fail("invalid reverse tensor product size");
        p.stripes = stripes;
        // Successive dispatches add to the same bounded scratch space.
        c.alloc(g.partial, size_t(g.e) * stripes * 3);
        c.zero(g.partial);
        for (const auto& group : reverse)
            c.kernel(group.name.c_str(), size_t(g.n) * group.width, p,
                     {&g.offset, &g.transpose, &g.edges, &g.geom, &g.Y, &radial, &x, &phi, dx, &g.partial});
        c.kernel("combine_forces", g.e, p, {&g.partial, &g.force});
        c.boundary("gpu_reverse_convolution_s");
    }
};
} // namespace symmetrix_metal
