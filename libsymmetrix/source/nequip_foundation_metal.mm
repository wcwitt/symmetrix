#include "nequip_foundation_metal.hpp"
#include "nequip_foundation.hpp"
#include "metal_tensor_product.hpp"

namespace {
using namespace symmetrix_metal;
using Model = NequIPFoundation<float>;
constexpr const char* nequip_source = R"metal(
#ifdef TP_COMPENSATED
struct Dense {uint n,k,xo,yo,add;};
kernel void compensated_dense(constant Dense& p, device const float* x, device const float* w,
                              device float* y, uint id [[thread_position_in_grid]]) {
    uint row=id/p.n,col=id%p.n;
    float sum=0.f,correction=0.f;
    for(uint q=0;q<p.k;q++)
        tp_add(sum,correction,x[p.xo+row*p.k+q]*w[q*p.n+col]);
    y[p.yo+id]=(p.add ? y[p.yo+id] : 0.f)+sum;
}
#endif
struct Gate { int n,scalars,width,l,channels,gate,ao,ho,reverse; float scale; };
kernel void activate(constant Gate& p,device const float* a,device float* h,device float* da,
                     uint id [[thread_position_in_grid]]) {
    uint i=id/p.channels,k=id%p.channels,g=i*p.width+p.gate+k;
    float z=a[g], s=1.f/(1.f+exp(-z)), value=p.scale*z*s;
    float d=p.scale*s*(1.f+z*(1.f-s));
    if(!p.l) {
        if(p.reverse) da[g]=d*h[id]; else h[id]=value;
        return;
    }
    float dot=0;
    for(int m=0;m<2*p.l+1;++m) {
        uint ix=(i*(2*p.l+1)+m)*p.channels+k;
        uint x=p.ao*p.n+ix, y=p.ho*p.n+ix;
        if(p.reverse) { dot+=a[x]*h[y]; da[x]=value*h[y]; }
        else h[y]=a[x]*value;
    }
    if(p.reverse) da[g]=dot*d;
}
struct Output {int width,types; float scale,cutoff,power;};
kernel void readout(constant Output& p, device const int* species,device const float* a,
    device const float* w,device const float* scales,device float* grad,device float* energies,
    device const int* start,device const int4* edges,device const float4* geom,
    device const float* distance,device const float2* zbl,device packed_float3* force,
    uint id [[thread_position_in_grid]]) {
    uint i=id/32,lane=id%32; int type=species[i];
    float scale=p.scale*scales[type],energy=0;
    for(int k=int(lane);k<p.width;k+=32) {
        uint ix=i*p.width+k; float z=a[ix],s=1.f/(1.f+exp(-z));
        energy+=scale*w[k]*z*s;
        grad[ix]=scale*w[k]*s*(1.f+z*(1.f-s));
    }
    if(p.power>0) for(int e=start[i]+int(lane);e<start[i+1];e+=32) {
        float2 pair=zbl[type*p.types+edges[e].w];
        float r=distance[e],u=r/p.cutoff,m=p.power;
        float4 ex=-float4(.20162f,.40290f,.94229f,3.19980f)*pair.x;
        float4 v=float4(.02817f,.28022f,.50986f,.18175f)*exp(ex*r);
        float psi=dot(v,float4(1)),dpsi=dot(v,ex),um=pow(u,m-1);
        float fc=1.f+um*u*(-.5f*(m+1)*(m+2)+u*(m*(m+2)-.5f*(m+1)*m*u));
        float df=-.5f*m*(m+1)*(m+2)*um*(1-u)*(1-u)/p.cutoff;
        energy+=pair.y/r*psi*fc;
        force[e]=packed_float3(-geom[e].xyz*(pair.y/r*((dpsi-psi/r)*fc+psi*df)));
    }
    energy=simd_sum(energy);
    if(!lane) energies[i]=energy;
}
)metal";

struct Layer {
    TensorProduct tp;
    Buffer x, a;
    std::vector<Buffer> up, projection;
    std::vector<std::vector<Buffer>> skip;
};
struct Engine final : NequIPMetal {
    Context ctx;
    const bool precise;
    Graph graph;
    std::vector<Layer> layers;
    Buffer h, phi, da, dh, dx, energy, readout, scales, zbl, r;
    int maxPhi = 0, maxA = 0, maxH = 1;
    void weight(Buffer& b, const Model::Weight& w, int rows, int cols) {
        if (w.w.size() != size_t(rows) * cols) fail("invalid NequIP matrix");
        float* out = ctx.alloc(b, w.w.size());
        for (int j = 0; j < cols; ++j)
            for (int i = 0; i < rows; ++i)
                out[i * cols + j] = w.w[(j / 16 * rows + i) * 16 + j % 16];
    }
    Engine(Model& m, Stats& stats) : ctx(stats), precise(m.precise), layers(m.num_layers) {
        TensorShaders shaders;
        stats["layers"] = m.num_layers;
        stats["l_max"] = m.l_max;
        ctx.upload(readout, m.readout_weights);
        ctx.upload(scales, m.per_type_scale);
        ctx.upload(zbl, m.zbl);
        for (int t = 0; t < m.num_layers; ++t) {
            auto& a = m.layers[t];
            auto& l = layers[t];
            auto& tp = l.tp;
            maxPhi = std::max(maxPhi, a.Phi_width);
            maxA = std::max(maxA, a.A_width);
            maxH = std::max(maxH, a.H_width);
            tp.nf = a.num_functions;
            tp.knots = t == 0 ? m.K : 0;
            tp.inv_h = float(1 / m.h);
            for (auto& ins : a.instructions) {
                int n2 = 2 * ins.l2 + 1, l = ins.l3;
                int begin = int(tp.terms.size());
                for (auto& c : ins.terms)
                    tp.terms.push_back({c.z / n2, ins.l2 * ins.l2 + c.z % n2, c.m3, c.c});
                tp.paths.push_back({ins.mul, ins.woff, int(a.H_offset[ins.l1]), (2 * ins.l1 + 1) * ins.mul,
                                    2 * ins.l1 + 1, int(a.Phi_offset[l]), (2 * l + 1) * a.Phi_mul[l], ins.col,
                                    a.Phi_mul[l], 2 * l + 1, begin, int(tp.terms.size())});
            }
            tp.pack(ctx, m.num_lm);
            // The first layer has no input features and uses the constant-input path.
            if (t) {
                tp.specialize(shaders, true, precise);
                stats["forward_groups"] += tp.forward.size();
            }
            float* radial = ctx.alloc(tp.radial, a.R.size());
            for (size_t j = 0; j < a.R.size() / 4; ++j)
                for (int k = 0; k < 4; ++k)
                    radial[4 * j + k] = a.R[(j / 8 * 4 + k) * 8 + j % 8];
            a.R.clear();
            a.R.shrink_to_fit();
            l.up.resize(m.l_max + 1);
            l.projection.resize(m.l_max + 1);
            l.skip.resize(m.l_max + 1);
            for (int d = 0; d <= m.l_max; ++d) {
                int H = a.H_mul[d], A = a.A_mul[d];
                if (t && H) weight(l.up[d], a.X_weights[d], H, H);
                if (A) weight(l.projection[d], a.A_weights[d], a.Phi_mul[d], A);
                if (!a.A_sc_weights.empty())
                    for (auto& s : a.A_sc_weights[d])
                        weight(l.skip[d].emplace_back(), s, H, A);
            }
        }
        stats["forward_pipelines"] = std::count_if(shaders.names.begin(), shaders.names.end(), [](const auto& entry) {
            return entry.second.starts_with("forward_");
        });
        std::string options = precise ? "#define TP_COMPENSATED\n" : "";
        ctx.compile(options + tensor_source + nequip_source + shaders.code);
    }
    // Keep MPS for reverse products and for all products in the default path.
    void forward(int m, int n, int k, const Buffer& x, size_t xo, const Buffer& w, const Buffer& y, size_t yo,
                 bool add = false) {
        if (!precise) return ctx.gemm(m, n, k, x, xo, w, y, yo, false, add);
        if (!m || !n || !k) return;
        if (xo + size_t(m) * k > UINT32_MAX || yo + size_t(m) * n > UINT32_MAX || size_t(k) * n > UINT32_MAX)
            fail("NequIP compensated matrix exceeds Metal index range");
        struct Dense {
            unsigned n, k, xo, yo, add;
        } p{unsigned(n), unsigned(k), unsigned(xo), unsigned(yo), unsigned(add)};
        ctx.kernel("compensated_dense", size_t(m) * n, p, {&x, &w, &y});
    }
    void prepare(Model& m) {
        const size_t n = m.N;
        graph.allocate(ctx, m.N, m.start.back(), m.num_lm);
        ctx.upload<int>(graph.start, m.start);
        ctx.upload<int>(graph.elem, m.elem);
        ctx.upload(r, m.r);
        auto* edges = graph.edges.data<int>();
        float *geom = graph.geom.data(), *Y = graph.Y.data();
        for (int i = 0; i < m.N; ++i)
            for (int e = m.start[i]; e < m.start[i + 1]; ++e) {
                double dist = m.r[e];
                if (!(dist > 0)) fail("NequIP requires positive edge lengths");
                int k = std::min(int(dist / m.h), m.K - 1);
                edges[4 * e] = i;
                edges[4 * e + 1] = m.neigh_rows[e];
                edges[4 * e + 2] = k;
                edges[4 * e + 3] = m.neigh_elem[e];
                const double u[] = {m.xyz[3 * e] / dist, m.xyz[3 * e + 1] / dist, m.xyz[3 * e + 2] / dist};
                for (int d = 0; d < 3; ++d)
                    geom[4 * e + d] = float(u[d]);
                geom[4 * e + 3] = float(dist / m.h - k);
                double s[25], g[25][3] = {};
                solid_harmonics(u[2], u[0], u[1], s);
                for (const auto& t : nequip_foundation::grad_terms)
                    if (t.lm < m.num_lm) g[t.lm][t.d] += t.c * nequip_foundation::sh_c[t.mp] * s[t.mp];
                for (int lm = 0; lm < m.num_lm; ++lm) {
                    auto* out = Y + 4 * (size_t(e) * m.num_lm + lm);
                    int l = lm < 1 ? 0 : lm < 4 ? 1 : lm < 9 ? 2 : lm < 16 ? 3 : 4;
                    double value = nequip_foundation::sh_c[lm] * s[lm];
                    // The JSON loader folds Y00 into the l2=0 radial splines.
                    out[3] = lm ? float(value) : 1.f;
                    for (int d = 0; d < 3; ++d)
                        out[d] = float((g[lm][(d + 1) % 3] - l * value * u[d]) / dist);
                }
            }
        graph.invert();
        for (int t = 0; t < m.num_layers; ++t) {
            ctx.alloc(layers[t].a, n * m.layers[t].A_width);
            ctx.alloc(layers[t].x, t ? n * m.layers[t].H_width : 1);
        }
        ctx.alloc(phi, n * maxPhi);
        ctx.alloc(h, n * maxH);
        ctx.alloc(dh, n * maxH);
        ctx.alloc(dx, n * maxH);
        ctx.alloc(da, n * maxA);
        ctx.alloc(energy, n);
    }
    void gate(Model& m, int t, bool adj) {
        auto& a = m.layers[t];
        auto& b = m.layers[t + 1];
        int g = 0;
        for (int d = 0; d <= m.l_max; ++d) {
            struct {
                int n, scalars, width, l, channels, gate, ao, ho, reverse;
                float scale;
            } p{m.N, a.num_scalars,      a.A_mul[0],         d,        b.H_mul[d],
                g,   int(a.A_offset[d]), int(b.H_offset[d]), int(adj), m.gate_cst};
            ctx.kernel("activate", size_t(m.N) * p.channels, p, {&layers[t].a, adj ? &dh : &h, &da});
            g += p.channels;
        }
    }
    void up(Model& m, int t, bool adj) {
        auto& a = m.layers[t];
        auto& l = layers[t];
        for (int d = 0; d <= m.l_max; ++d)
            if (int k = a.H_mul[d]) {
                size_t o = m.N * a.H_offset[d];
                if (adj)
                    ctx.gemm(m.N * (2 * d + 1), k, k, dx, o, l.up[d], dh, o, true, true);
                else
                    forward(m.N * (2 * d + 1), k, k, h, o, l.up[d], l.x, o);
            }
    }
    void project(Model& m, int t, bool adj) {
        auto& a = m.layers[t];
        auto& l = layers[t];
        if (adj) ctx.zero(dh);
        for (int d = 0; d <= m.l_max; ++d)
            if (int k = a.A_mul[d]) {
                int w = a.Phi_mul[d], rows = 2 * d + 1;
                size_t x = m.N * a.Phi_offset[d], y = m.N * a.A_offset[d];
                if (adj)
                    ctx.gemm(m.N * rows, w, k, da, y, l.projection[d], phi, x, true);
                else
                    forward(m.N * rows, k, w, phi, x, l.projection[d], l.a, y);
                if (!l.skip[d].empty())
                    for (auto [b, e, s] : m.segments) {
                        int v = a.H_mul[d];
                        size_t z = m.N * a.H_offset[d] + size_t(b) * rows * v, o = y + size_t(b) * rows * k;
                        if (adj)
                            ctx.gemm((e - b) * rows, v, k, da, o, l.skip[d][s], dh, z, true);
                        else
                            forward((e - b) * rows, k, v, h, z, l.skip[d][s], l.a, o, true);
                    }
            }
    }
    void run(Model& m, Stats& stats) override {
        @autoreleasepool {
            auto start = Clock::now();
            prepare(m);
            stats["graph_s"] += std::chrono::duration<double>(Clock::now() - start).count();
            ctx.begin();
            for (int t = 0; t < m.num_layers; ++t) {
                auto& l = layers[t];
                if (t) up(m, t, false);
                l.tp.dispatch(ctx, graph, l.x, phi, nullptr, !t);
                project(m, t, false);
                if (t + 1 < m.num_layers) gate(m, t, false);
            }
            ctx.zero(graph.force);
            struct {
                int width, types;
                float scale, cutoff, power;
            } p{m.layers.back().A_mul[0], m.num_elements, m.gate_cst, float(m.r_cut), m.has_zbl ? float(m.zbl_p) : 0.f};
            ctx.kernel("readout", size_t(m.N) * 32, p,
                       {&graph.elem, &layers.back().a, &readout, &scales, &da, &energy, &graph.start, &graph.edges,
                        &graph.geom, &r, &zbl, &graph.force});
            for (int t = m.num_layers - 1; t >= 0; --t) {
                auto& l = layers[t];
                if (t + 1 < m.num_layers) gate(m, t, true);
                project(m, t, true);
                ctx.zero(dx);
                l.tp.dispatch(ctx, graph, l.x, phi, &dx, !t);
                if (t) up(m, t, true);
            }
            ctx.finish("nequip_gpu_s");
            m.node_energies.resize(m.N);
            for (int i = 0; i < m.N; ++i)
                m.node_energies[i] = energy.data()[i] + m.per_type_shift[m.elem[i]];
            m.edge_forces.assign(graph.force.data(), graph.force.data() + 3LL * graph.e);
        }
    }
};
} // namespace
std::unique_ptr<NequIPMetal> make_nequip_metal(NequIPFoundation<float>& m, Stats& stats) {
    @autoreleasepool {
        return std::make_unique<Engine>(m, stats);
    }
}
