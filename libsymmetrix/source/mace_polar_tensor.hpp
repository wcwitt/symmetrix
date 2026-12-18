#pragma once
#include "metal_tensor_product.hpp"

namespace symmetrix_metal {
// Polar paths read the same four input components. Generate fixed offsets
// for their angular couplings so the compiler can keep the output rows in
// registers. Retain the split coefficients and the original summation order.
inline std::vector<TensorProduct::Group> polar_forward(const TensorProduct& tp,TensorShaders& shaders) {
    std::vector<TensorProduct::Group> groups;
    for(size_t first=0;first<tp.paths.size();first+=2) {
        const auto& input=tp.paths[first];
        size_t last=std::min(first+2,tp.paths.size());
        int rows=0;
        for(size_t j=first;j<last;++j) rows+=tp.paths[j].rows;
        int width=((input.channels+31)/32)*32;
        std::ostringstream s;
        s.imbue(std::locale::classic());
        s<<R"metal((constant TPParams& p, device const int* start,device const int4* edges,
    device const float2* loc,device const float2* Y,device const float2* radial,
    device const float2* X,device float2* phi,device const float2* cg,
    uint id [[thread_position_in_grid]]) {
)metal";
        s<<"    constexpr uint W="<<width<<", C="<<input.channels<<";\n"
         <<"    uint i=id/W, k=id%W; if(k>=C) return;\n"
         <<"    float2 z["<<rows<<"]={};\n"
         <<"    for(int e=start[i];e<start[i+1];++e) {\n"
         <<"        int4 edge=edges[e]; uint y=e*p.ny;\n"
         <<"        uint x=edge.y*"<<input.xstride<<"+k;\n";
        rows=0;
        for(size_t j=first;j<last;++j) {
            const auto& a=tp.paths[j];
            s<<"        {float2 r=cubic2(radial+4*radial_index(p,edge,"<<a.weight<<"+k),loc[e]);\n";
            for(int t=a.begin;t<a.end;++t) {
                auto c=tp.terms[t];
                int u=rows+c.out;
                s<<"         {float2 v=times2(r,X[x+"<<c.x*a.channels<<"]), w=times2(Y[y+"<<c.y<<"],cg["<<t<<"]);\n"
                 <<"         z["<<u<<"]=plus2(z["<<u<<"],times2(v,w));}\n";
            }
            s<<"        }\n";
            rows+=a.rows;
        }
        s<<"    }\n";
        rows=0;
        for(size_t j=first;j<last;++j) {
            const auto& a=tp.paths[j];
            for(int m=0;m<a.rows;++m)
                s<<"    phi[i*"<<a.stride<<"+"<<a.column+m*a.step<<"+k]=z["<<rows+m<<"];\n";
            rows+=a.rows;
        }
        s<<"}\n";
        groups.push_back({shaders.add("polar_forward_",s.str()),width});
    }
    return groups;
}
} // namespace symmetrix_metal
