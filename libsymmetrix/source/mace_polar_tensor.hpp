#pragma once
#include "metal_tensor_product.hpp"

namespace symmetrix_metal {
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
