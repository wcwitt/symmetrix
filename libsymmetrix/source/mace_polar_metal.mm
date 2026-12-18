#include "mace_polar_metal.hpp"
#include "mace_polar.hpp"
#include "metal_tensor_product.hpp"
#include "mace_polar_msl.hpp"
#include "mace_polar_compensated.hpp"
#include "mace_polar_fft.hpp"
#include "sphericart.hpp"

#include <cmath>
#include <deque>
#include <numeric>

namespace {
using namespace symmetrix_metal;
using Linear=MACEPolar::Linear;
using Vector=std::vector<double>;
struct P {
    int n=0,c=0,i=0,j=0,k=0,l=0,m=0,o=0;
    float a=0,b=0;
};
static_assert(sizeof(P)==40);
struct Tensor {
    int width;
    Buffer value,grad,compensated;
};
using T=Tensor*;
using Split=std::array<float,2>;
Split split(double x) {return {float(x),float(x-float(x))};}

// Forward reciprocal projection only. The exact structure factors are
// also consumed by the direct reverse pass and stress calculation.
struct PolarProjection {
    static constexpr int order=16;
    static constexpr double pi=3.14159265358979323846;
    enum class Mode { Auto, Direct, FFT };
    Mode mode=Mode::Auto;
    Buffer index,correction,roots,reverse,grid,first,weights;
    std::vector<double> cached_cell;
    int cached_modes=0, dimension=0;
    double reciprocal[3][3]{};

    PolarProjection() {
        const char* v=std::getenv("SYMMETRIX_METAL_POLAR_PROJECTION");
        if(!v || std::string(v)=="auto") return;
        if(std::string(v)=="direct") mode=Mode::Direct;
        else if(std::string(v)=="fft") mode=Mode::FFT;
        else fail("SYMMETRIX_METAL_POLAR_PROJECTION must be auto, direct or fft");
    }
    std::string source() const {
        if(mode==Mode::Direct) return {};
        return "\nenum { fft_order="+std::to_string(order)+" };\n"+polar_fft_source;
    }
    int select(const MACEPolar& m,std::span<const double> cell) const {
        // Keep at least four samples per shortest period on every axis.
        // Merely passing the Nyquist test is insufficient for interpolation.
        int d=64;
        for(const auto& k:m.kvec) for(int i=0;i<3;++i) {
            const double* a=cell.data()+3*i;
            double h=std::inner_product(a,a+3,k.begin(),0.)/(2*pi);
            if(!std::isfinite(h) || std::abs(h-std::round(h))>1.e-7 ||
               std::abs(h)>32.5) return 0;
            if(std::abs(h)>16.5) d=128;
        }
        return d;
    }
    void set_cell(Context& ctx,const MACEPolar& m,std::span<const double> cell,int d,int sigmas) {
        cached_cell.clear();
        const auto* a=cell.data();
        for(int h=0;h<3;++h) {
            auto* u=a+3*((h+1)%3);auto* w=a+3*((h+2)%3);
            auto& b=reciprocal[h];
            for(int j=0;j<3;++j) b[j]=u[(j+1)%3]*w[(j+2)%3]-u[(j+2)%3]*w[(j+1)%3];
            double det=std::inner_product(b,b+3,a+3*h,0.);
            for(auto& x:b) x/=det;
        }
        // setup_kspace provides a unique half-space list. The correction
        // removes the Fourier response of the cardinal B-spline stencil.
        auto* idx=ctx.alloc<int>(index,2*m.kvec.size());
        auto* corr=ctx.alloc<Split>(correction,m.kvec.size());
        for(size_t j=0;j<m.kvec.size();++j) {
            int pos=0,neg=0;
            double scale=1;
            for(int axis=2;axis>=0;--axis) {
                auto* v=a+3*axis;
                int h=std::lround(std::inner_product(v,v+3,m.kvec[j].begin(),0.)/(2*pi));
                pos=d*pos+(h+d)%d;
                neg=d*neg+(d-h)%d;
                double s=pi*h/d;
                if(h) scale*=std::pow(s/std::sin(s),order);
            }
            idx[2*j]=pos;idx[2*j+1]=neg;
            corr[j]=split(scale);
        }
        auto* root=ctx.alloc<Split>(roots,d);
        auto* rev=ctx.alloc<int>(reverse,d);
        for(int j=0;j<d;++j) {
            int r=0;
            for(int i=1;i<d;i*=2) r=2*r+int(bool(j&i));
            rev[j]=r;
            if(j<d/2) {
                root[2*j]=split(std::cos(j*2*pi/d));
                root[2*j+1]=split(std::sin(j*2*pi/d));
            }
        }
        ctx.alloc(grid,16LL*sigmas*d*d*d);
        dimension=d;
        cached_modes=int(m.kvec.size());
        cached_cell.assign(cell.begin(),cell.end());
    }
    bool prepare(Context& ctx,const MACEPolar& m,int n,int sigmas,std::span<const double> cell) {
        size_t k=m.kvec.size();
        if(mode==Mode::Direct || k==0) return false;
        // A direct sum avoids the launch and grid costs for small systems.
        if(mode==Mode::Auto && n*k<8ULL*64*64*64) return false;
        bool same=k==size_t(cached_modes) && cached_cell.size()==9 &&
                  std::equal(cached_cell.begin(),cached_cell.end(),cell.begin());
        int d=same ? dimension : select(m,cell);
        size_t points=size_t(d)*d*d,planes=4ULL*sigmas;
        if(!d || planes*points>UINT32_MAX || planes*n*32>UINT32_MAX ||
           planes*k>UINT32_MAX || ctx.max_threads("fft_axis")<128 ||
           16*planes*points>ctx.max_buffer_length()) {
            if(mode==Mode::FFT) fail("PolarMACE FFT grid cannot resolve this cell or exceeds device limits");
            return false;
        }
        if(mode==Mode::Auto && n*k<8*points) return false;
        if(!same) set_cell(ctx,m,cell,d,sigmas);

        // Update the interpolation stencil once per geometry for all fields.
        auto* start=ctx.alloc<int>(first,3LL*n);
        auto* w=ctx.alloc<Split>(weights,3LL*n*order);
        for(int i=0;i<n;++i) for(int h=0;h<3;++h) {
            auto& b=reciprocal[h];
            double f=std::inner_product(b,b+3,m.inverted_positions.data()+3*i,0.);
            double x=(f-std::floor(f))*d;
            int l=int(std::floor(x));
            start[3*i+h]=(l-order/2+1+d)%d;
            double t=x-l,coeff[order]={1-t,t};
            for(int v=3;v<=order;++v) {
                coeff[v-1]=t*coeff[v-2]/(v-1);
                for(int j=1;j<v-1;++j)
                    coeff[v-j-1]=((t+j)*coeff[v-j-2]+(v-j-t)*coeff[v-j-1])/(v-1);
                coeff[0]*=(1-t)/(v-1);
            }
            for(int j=0;j<order;++j) w[(3*i+h)*order+j]=split(coeff[j]);
        }
        return true;
    }
    void project(Context& ctx,P p,Buffer& kv,Buffer& basis,Buffer& factors,Buffer& out,
                 Buffer& q,const Buffer* self,const Buffer* norms) {
        size_t planes=size_t(p.c)*p.i*2;
        int d=dimension;
        p.l=d;
        ctx.zero(grid);
        ctx.kernel("fft_scatter",planes*p.j,p,{&index,&correction,&kv,&basis,&factors,&grid});
        for(int stride=1;stride<=d*d;stride*=d) {
            p.k=stride;
            ctx.kernel("fft_axis",planes*d*d*d/2,p,{&grid,&roots,&reverse});
        }
        ctx.kernel("fft_interpolate",planes*p.n*32,p,{&first,&weights,&grid,&out,&q,self,norms});
    }
};

struct Engine final:PolarMetal {
    PolarProjection projection;
    bool use_fft=false;
    MACEPolar model;
    Context ctx;
    Graph graph;
    TensorProduct tp;
    int N=0,C,EC,B,S,K,knots;
    double step;
    Buffer radial,density[2],field_constants,positions,kv,pos_residual,k_residual,basis[2],factors[3],dual[2];
    Buffer position_force,virial,energy;
    Buffer pos2,kv2,basis2[2],exact_factors;
    Buffer splines[2],rho2[2],angles,locations,couplings;
    std::map<const void*,Buffer> weights,split_weights;
    std::deque<Tensor> tensors;
    size_t cursor=0;
    std::vector<std::function<void()>> reverse;
    sphericart::SphericalHarmonics<double> angular{3};

    explicit Engine(const std::string& file):model(file),ctx(profile) {
        auto& m=model;
        atomic_numbers=m.atomic_numbers;
        r_cut=m.r_cut;
        C=m.num_channels; EC=m.num_edge_channels; B=m.num_basis_0; S=int(m.feature_sigmas.size());
        if(C<1 || EC<1 || B<1 || !S || m.num_elements<1 || m.A0_splines.empty())
            fail("invalid PolarMACE dimensions");
        knots=int(m.A0_splines[0].coefficients().size()/4);
        step=(r_cut-m.radial_spline_r_min)/knots;
        profile["channels"]=C;
        profile["edge_channels"]=EC;
        profile["field_widths"]=S;
        // Pack the same cubic coefficients used by the FP64 CPU implementation.
        tp.nf=EC*int(m.Phi1_l.size());
        tp.knots=knots;
        for(int l=0;l<2;++l) {
            auto& sets=l ? m.spl_set_1 : m.spl_set_0;
            auto& rho=l ? m.A1_splines : m.A0_splines;
            size_t pairs=size_t(m.num_elements)*m.num_elements;
            if(sets.size()!=pairs || rho.size()!=pairs) fail("incomplete ordered pair tables");
            int cols=l ? tp.nf : B;
            if(pairs*knots*cols>INT_MAX) fail("radial table too large for Metal indexing");
            auto* data=ctx.alloc(l?tp.radial:radial,pairs*knots*cols*4);
            auto* scale=ctx.alloc(density[l],pairs*knots*4);
            auto* coef=ctx.alloc<Split>(splines[l],pairs*knots*cols*4);
            auto* dens=ctx.alloc<Split>(rho2[l],pairs*knots*4);
            for(size_t ab=0;ab<pairs;++ab) {
                auto src=sets[ab]->coefficients();
                auto& d=rho[ab].coefficients();
                if(src.size()!=size_t(knots)*cols*4 || d.size()!=size_t(knots)*4)
                    fail("PolarMACE spline grids must agree");
                std::copy(d.begin(),d.end(),scale+ab*knots*4);
                std::transform(d.begin(),d.end(),dens+ab*knots*4,split);
                for(int r=0;r<knots;++r) for(int f=0;f<cols;++f) for(int a=0;a<4;++a) {
                    size_t i=((ab*knots+r)*cols+f)*4+a;
                    coef[i]=split(src[(4*r+a)*cols+f]);
                    data[i]=coef[i][0];
                }
            }
            sets.clear(); rho.clear();
        }
        std::vector<Split> cg;
        for(int w=0;w<int(m.Phi1_l.size());++w) {
            int l=m.Phi1_l[w],rows=2*l+1;
            int stride=int(std::count(m.Phi1_l.begin(),m.Phi1_l.end(),l));
            int col=m.num_lme,begin=int(tp.terms.size());
            for(auto v:m.Phi1_spec) if(v[1]==w) col=std::min(col,v[0]);
            if(col<0 || col+(rows-1)*stride>=m.num_lme) fail("unsupported PolarMACE tensor-product layout");
            for(size_t j=0;j<m.Phi1_cg_spec.size();++j) {
                auto [idx,lm]=m.Phi1_cg_spec[j];
                auto [o,path,x]=m.Phi1_spec.at(idx);
                if(path!=w) continue;
                if((o-col)%stride) fail("inconsistent PolarMACE tensor-product order");
                cg.push_back(split(m.Phi1_clebsch_gordan.at(j)));
                tp.terms.push_back({x,lm,(o-col)/stride,float(m.Phi1_clebsch_gordan.at(j))});
            }
            tp.paths.push_back({EC,w*EC,0,4*EC,4,0,m.num_lme*EC,col*EC,stride*EC,rows,begin,int(tp.terms.size())});
        }
        tp.pack(ctx,16);
        TensorShaders shaders;
        tp.specialize(shaders);
        ctx.compile(std::string(tensor_source)+polar_struct+compensated_source+polar_source+shaders.code+projection.source());
        ctx.upload<Split>(couplings,cg);
        auto* f=ctx.alloc(field_constants,8*S);
        for(int i=0;i<4*S;++i) {
            f[2*i]=float(m.field_self.at(i));
            f[2*i+1]=float(m.field_norms.at(i));
        }
    }

    // All parameters outlive the evaluator. Use their identities to upload each
    // array once. The tape holds stable pointers into reusable tensor storage.
    template<class U=float,class V> const Buffer* parameter(const V& v) {
        auto& b=weights[&v];
        if(!b.object) ctx.upload<U>(b,v);
        return &b;
    }
    const Buffer* compensated(const Vector& v) {
        auto& b=split_weights[&v];
        if(!b.object) std::transform(v.begin(),v.end(),ctx.alloc<Split>(b,v.size()),split);
        return &b;
    }
    T tensor(int width) {
        if(width<=0 || size_t(N+1)*width>INT_MAX) fail("invalid PolarMACE workspace size");
        if(cursor==tensors.size()) tensors.emplace_back();
        T t=&tensors[cursor++];
        t->width=width;
        // One extra row lets strided MPS views begin inside the first row.
        ctx.alloc(t->value,size_t(N)*width);
        ctx.alloc(t->grad,size_t(N+1)*width);
        ctx.zero(t->grad);
        ctx.alloc<Split>(t->compensated,size_t(N)*width);
        ctx.zero(t->compensated);
        return t;
    }
    void adjoint(const char* name,size_t count,P p,std::initializer_list<const Buffer*> buffers) {
        // The initializer list itself expires here. Capture an owning copy.
        std::vector<const Buffer*> args(buffers);

        reverse.emplace_back([this,name,count,p,args=std::move(args)] {ctx.kernel(name,count,p,args);});
    }
    void bias(T y,const Vector& w,int cols,int off=0,bool species=false) {
        if(w.empty()) return;
        if(cols+off>y->width || size_t(cols)*(species?model.num_elements:1)!=w.size())
            fail("invalid PolarMACE bias");
        ctx.kernel("bias2",size_t(N)*cols,P{N,cols,y->width,off,int(species)},
            {&y->compensated,compensated(w),&graph.elem});

    }
    void product(T x,T y,const Vector& w,int a,int b,int xo=0,int yo=0) {
        if(!a || !b) return;
        if(xo+a>x->width || yo+b>y->width || w.size()!=size_t(a)*b)
            fail("invalid PolarMACE projection");
        auto* matrix=parameter(w);
        ctx.kernel("dense2",size_t(N)*b,P{N,0,a,b,x->width,y->width,xo,yo},
            {&x->compensated,compensated(w),&y->compensated});
        if(a>=16 && b>=16 && (a|b|x->width|y->width|xo|yo)%4==0) {
            reverse.emplace_back([=,this]{
                ctx.gemm(N,a,b,y->grad,yo,*matrix,x->grad,xo,true,true,y->width,x->width);
            });
        } else {
            P p{N,0,a,b,x->width,y->width,xo,yo};

            reverse.emplace_back([=,this]{ctx.kernel("dense",size_t(N)*a,p,{&x->grad,matrix,&y->grad});});
        }
    }
    T linear(T x,const Linear& l,T y=nullptr) {
        if(!y) y=tensor(l.off_out.back());
        for(int d=0;d<int(l.out.size());++d) for(int m=0;m<2*d+1;++m)
            product(x,y,l.weights[d],l.in[d],l.out[d],l.off_in[d]+m*l.in[d],l.off_out[d]+m*l.out[d]);
        bias(y,l.bias,int(l.bias.size()));
        return y;
    }
    T activate(T x,double scale,const MACEPolar::Gate* g=nullptr) {
        int s=g?g->scalars:x->width;
        T y=tensor(g?g->dim_out:s);
        auto apply=[&](int count,int gate,int out,int rows,int start,double factor) {
            P p{N,count,x->width,y->width,gate,out,rows,start};
            p.a=float(factor); p.b=float(factor-p.a);
            ctx.kernel("activation2",size_t(N)*count,p,{&x->compensated,&y->compensated});
            adjoint("activation",size_t(N)*count,p,{&x->value,&y->value,&x->grad,&y->grad});
        };
        apply(s,0,0,0,0,scale);
        if(g) {
            if(g->dim_in!=x->width) fail("invalid gate width");
            int a=g->mul[0],b=s,i=s;
            for(int l=1;l<int(g->mul.size());++l) {
                int count=g->mul[l], rows=2*l+1;
                apply(count,i,b,rows,a,g->gate_constant);
                i+=count; a+=rows*count; b+=rows*count;
            }
        }
        return y;
    }
    T gate(T x,const MACEPolar::Gate& g) {return activate(x,g.scalar_constant,&g);}
    T readout(T x,const MACEPolar::BiasReadout& r) {
        auto a=activate(linear(x,r.linear_1),r.act);
        return linear(activate(linear(a,r.linear_mid),r.act),r.linear_2);
    }
    T readout(T x,const MACEPolar::GatedReadout& r) {
        auto a=gate(linear(x,r.linear_1),r.gate_1);
        return linear(gate(linear(a,r.linear_mid),r.gate_2),r.linear_2);
    }
    T mlp(T x,const MACEPolar::MLP& network) {
        for(auto& l:network.layers) {
            T z=tensor(l.out);
            product(x,z,l.weights,l.in,l.out);
            bias(z,l.bias,l.out);
            if(l.ln_weights.empty()) x=z;
            else {
                x=tensor(l.out);
                P p{N,l.out}; p.a=float(l.ln_eps);
                ctx.kernel("norm2",size_t(N)*32,p,{&z->compensated,&x->compensated,
                    compensated(l.ln_weights),compensated(l.ln_bias)});
                adjoint("normalize_hidden",size_t(N)*32,p,{&z->value,&x->value,&z->grad,&x->grad,
                    parameter(l.ln_weights),parameter(l.ln_bias)});
            }
        }
        return x;
    }
    void dot(T x,T y,const MACEPolar::Dot& w,T out,int off) {
        T z=tensor(4*C);
        for(int m=0;m<4;++m) product(y,z,w.weights[m>0],C,C,m*C,m*C);
        ctx.kernel("channel2",size_t(N)*C,P{N,C,off,0},{&x->compensated,&z->compensated,&out->compensated});
        adjoint("channel_product",size_t(N)*C,P{N,C,off,0},
             {&x->value,&z->value,&out->value,&x->grad,&z->grad,&out->grad});
    }
    T modulate(T x,T y,const MACEPolar::Modulation& w) {
        T z=tensor(2*C),out=tensor(4*C);
        for(int d=0;d<2;++d) product(y,z,w.weights[d],C,C,0,d*C);
        ctx.kernel("channel2",size_t(N)*C,P{N,C,0,1},{&x->compensated,&z->compensated,&out->compensated});
        adjoint("channel_product",size_t(N)*C,P{N,C,0,1},
             {&x->value,&z->value,&out->value,&x->grad,&z->grad,&out->grad});
        return out;
    }
    T normalize(T q,T f,double charge,double spin,bool update) {
        T out=tensor(8);
        if(q->width!=8 || f->width!=(update?10:2)) fail("unsupported PolarMACE charge channels");
        P p{N,f->width,update?2:0};
        p.a=float((charge+spin-1)/2); p.b=float((charge-spin+1)/2);
        ctx.kernel("conserve2",64,p,{&q->compensated,&f->compensated,&out->compensated});
        adjoint("conserve",64,p,{&q->value,&f->value,&out->value,&q->grad,&f->grad,&out->grad});
        return out;
    }
    T contract(T a,int layer) {
        auto& m=model;
        const auto& tree=layer?m.B1_spec:m.B0_spec;
        const auto& spec=layer?m.M1_spec:m.M0_spec;
        int count=layer?m.num_B1:m.num_B0;
        T b=tensor(count*C),out=tensor(4*C);
        if(a->width!=16*C) fail("unsupported PolarMACE contraction");
        using Triple=std::array<int,3>;
        P p{N,C,count,int(tree.size()),int(spec.size())};
        ctx.kernel("polynomial2",size_t(N)*C,p,{&a->compensated,&out->compensated,&b->compensated,
            parameter<Triple>(tree),compensated(layer?m.B1_coefficients:m.B0_coefficients),
            parameter<Triple>(spec),compensated(layer?m.M1_weights:m.M0_weights)});
        adjoint("polynomial",size_t(N)*C,p,
            {&a->value,&out->value,&a->grad,&out->grad,&b->value,&b->grad,
             parameter<Triple>(tree),parameter(layer?m.B1_coefficients:m.B0_coefficients),
             parameter<Triple>(spec),parameter(layer?m.M1_weights:m.M0_weights)});
        return out;
    }
    T scale(T x,int layer) {
        T y=tensor(x->width);
        ctx.kernel("density2",size_t(N)*32,P{N,x->width,knots},{&graph.start,&graph.edges,&locations,
            &rho2[layer],&x->compensated,&y->compensated});
        adjoint("density",size_t(N)*32,P{N,x->width,knots},{&graph.start,&graph.edges,&graph.geom,
            &density[layer],&x->value,&y->value,&x->grad,&y->grad,&graph.force});
        return y;
    }
    std::pair<T,T> local() {
        auto& m=model;
        T phi=tensor(16*m.num_elements*B);
        P p{N,B,m.num_elements,knots};
        ctx.kernel("basis2",size_t(N)*B*m.num_elements,p,
                   {&graph.start,&graph.edges,&locations,&angles,&splines[0],&phi->compensated});
        reverse.emplace_back([=,this]{
            ctx.kernel("polar_basis_force",size_t(graph.e)*32,p,
                       {&graph.edges,&graph.geom,&graph.Y,&radial,&phi->grad,&graph.force});
        });
        T x=scale(linear(phi,m.linear_0),0);
        bias(x,m.residual_0,m.mul_X[0],0,true);
        T h1=linear(contract(linear(gate(x,m.gate_0),m.linear_2_0),0),m.product_linear_0);
        bias(h1,m.skip_0,C,0,true);
        T edge=linear(h1,m.linear_up_1);
        T phi1=tensor(m.num_lme*EC);
        ctx.kernel("tensor2",size_t(N)*tp.nf,TPParams{N,tp.nf,16,knots,0,0,1},
             {&tp.path,&tp.term,&tp.owner,&graph.start,&graph.edges,&locations,&angles,&splines[1],
              &edge->compensated,&phi1->compensated,&couplings});
        reverse.emplace_back([=,this]{tp.dispatch(ctx,graph,edge->value,phi1->grad,&edge->grad);});
        T y=scale(linear(phi1,m.linear_1_1),1);
        linear(edge,m.residual_1,y);
        T h2=linear(contract(linear(gate(y,m.gate_1),m.linear_2_1),1),m.product_linear_1);
        linear(h1,m.skip_1,h2);
        return {h1,h2};
    }
    // Direct k-space fields and adjoints. The dual structure factors give the
    // second phase derivative and the cross term of the reciprocal virial.
    void structure(Buffer& w,Buffer& out,int cols,bool features) {
        ctx.kernel("structure",size_t(K)*cols*32,P{N,cols,features?S:1,K},{&positions,&kv,&basis[features],&w,&out,&pos_residual,&k_residual});
    }
    void project(Buffer& f,Buffer& out,float coeff) {
        P p{N,2,1,K}; p.a=coeff;
        ctx.kernel("project_field",size_t(N)*32,p,{&positions,&kv,&basis[0],&f,&out,&pos_residual,&k_residual});
    }
    void phase(Buffer& f,Buffer& w,int cols,bool features,float coeff) {
        P p{N,cols,features?S:1,K}; p.a=coeff;
        ctx.kernel("phase_force",size_t(N)*32,p,{&positions,&kv,&basis[features],&f,&w,&position_force,&pos_residual,&k_residual});
    }
    void stress(Buffer& x,Buffer& y,int cols,float coeff) {
        P p{N,cols}; p.a=coeff;
        ctx.kernel("field_virial",K,p,{&kv,&x,&y,&virial});
    }
    void field_forward(T q,int t,T v,double coeff) {
        int cols=t==2?1:2, sigmas=t==2?1:S;
        P p{N,cols,sigmas,K};
        p.a=float(coeff); p.b=float(coeff-p.a);
        ctx.kernel("structure2",size_t(K)*cols*32,p,{&pos2,&kv2,&basis2[0],&q->compensated,
            &exact_factors,&factors[t],&basis[0]});
        if(use_fft) projection.project(ctx,p,kv2,basis2[t!=2],exact_factors,v->compensated,q->compensated,
                                       compensated(model.field_self),compensated(model.field_norms));
        else ctx.kernel("project2",size_t(N)*sigmas*cols*32,p,{&pos2,&kv2,&basis2[t!=2],&exact_factors,
            &v->compensated,&q->compensated,compensated(model.field_self),compensated(model.field_norms)});
    }
    T field(T q,int t,double coeff) {
        T v=tensor(8*S);
        field_forward(q,t,v,coeff);
        reverse.emplace_back([=,this]{
            ctx.boundary("gpu_other_s");
            P p{N,0,S};
            // Last consumer of the forward fields. Their storage now holds
            // the gradient before self-interaction subtraction.
            ctx.kernel("convert_field",size_t(N)*8,p,{&q->value,&v->value,&field_constants,&q->grad,&v->grad});
            structure(v->value,dual[t],2,true);
            project(dual[t],q->grad,coeff);
            phase(dual[t],q->value,2,false,coeff);
            phase(factors[t],v->value,2,true,coeff);
            stress(dual[t],factors[t],2,coeff);
            ctx.boundary("gpu_reverse_field_s");
        });
        return v;
    }
    T charges(T h1,T h2,double charge,double spin) {
        auto& m=model;
        double pref=m.field_constant/m.volume;
        T source=linear(h1,m.sources[0]);
        linear(h2,m.sources[1],source);
        T q0=normalize(source,readout(h2,m.fukui),charge,spin,false);
        T local_energy=readout(h2,m.readout_1);
        T q=q0,v=nullptr,mix=linear(h1,m.mixer[0]);
        linear(h2,m.mixer[1],mix);
        for(int t=0;t<2;++t) {
            auto& u=m.updates[t];
            v=field(q,t,2*pref);
            T embed=linear(v,u.potential);
            linear(mix,u.node,embed);
            linear(q,u.charge,embed);
            T x=tensor(2*C);
            dot(mix,embed,u.dot,x,0);
            bias(x,u.source,C,C,true);
            T z=modulate(mix,mlp(x,u.mlp),u.out);
            q=normalize(q,readout(z,u.readout),charge,spin,true);
        }
        T sum=tensor(8);
        ctx.kernel("qsum2",size_t(N)*8,P{N},{&q->compensated,&q0->compensated,&sum->compensated});
        adjoint("qsum",size_t(N)*8,P{N},{&q->value,&q0->value,&sum->value,&q->grad,&q0->grad,&sum->grad});
        auto& e=m.electron;
        T x=tensor(2*C);
        dot(h2,linear(sum,e.q),e.dot_q,x,0);
        dot(h2,linear(v,e.v),e.dot_v,x,C);
        T electron=mlp(x,e.mlp);
        T rho=tensor(4),psi=tensor(4);
        ctx.kernel("spin_sum",size_t(N)*4,P{N},{&q->compensated,&rho->compensated});
        field_forward(rho,2,psi,pref);
        // Adjoint kernels can now use ordinary floats and MPS projections.
        for(size_t i=0;i<cursor;++i) {
            auto& t=tensors[i];
            ctx.kernel("round2",size_t(N)*t.width,P{N},{&t.compensated,&t.value});
        }
        phase(factors[2],rho->value,1,false,2*pref);
        stress(factors[2],factors[2],1,pref);
        ctx.kernel("polar_energy",size_t(N)*32,P{N,C},{&h1->value,parameter(m.readout_0),&local_energy->value,
            &electron->value,&rho->value,&psi->value,&energy,&h1->grad,&local_energy->grad,&electron->grad,&q->grad});
        return rho;
    }
    void reciprocal(std::span<const double> pos,std::span<const double> cell) {
        auto& m=model;
        m.setup_kspace(N,pos,cell);
        K=int(m.kvec.size());
        profile["k_vectors"]=K;
        if(size_t(K)*S*4>INT_MAX) fail("reciprocal basis too large");
        use_fft=projection.prepare(ctx,m,N,S,cell);
        profile["fft_grid"]=use_fft ? projection.dimension : 0;
        profile["fft_order"]=use_fft ? PolarProjection::order : 0;
        ctx.upload(positions,m.inverted_positions);
        auto* pos_exact=ctx.alloc<Split>(pos2,3LL*N);
        std::transform(m.inverted_positions.begin(),m.inverted_positions.end(),pos_exact,split);
        auto* k_exact=ctx.alloc<Split>(kv2,4LL*K);
        ctx.alloc(exact_factors,8LL*K);
        auto* res=ctx.alloc(pos_residual,3LL*N);
        for(int i=0;i<3*N;++i) res[i]=split(m.inverted_positions[i])[1];
        auto* low=ctx.alloc(k_residual,3LL*K);
        float* k=ctx.alloc(kv,4LL*K);
        for(int j=0;j<K;++j) {
            for(int d=0;d<3;++d) {
                k[4*j+d]=float(m.kvec[j][d]);
                k_exact[4*j+d]=split(m.kvec[j][d]);
                low[3*j+d]=k_exact[4*j+d][1];
            }
            k[4*j+3]=float(m.k2inv[j]);
            k_exact[4*j+3]=split(m.k2inv[j]);
        }
        for(int t=0;t<2;++t) {
            int sigmas=t?S:1;
            float* b=ctx.alloc(basis[t],16LL*sigmas*K);
            auto* w=ctx.alloc<Split>(basis2[t],4LL*sigmas*K);
            for(int j=0;j<K;++j) for(int lm=0;lm<4;++lm) for(int s=0;s<sigmas;++s) {
                int ix=(4*j+lm)*sigmas+s;
                auto value=t?m.feature_basis[ix]:m.density_basis[ix];
                auto deriv=t?m.feature_basis_deriv[j*S+s]:m.density_basis_deriv[j];
                double sigma=t?m.feature_sigmas[s]:m.density_sigma;
                w[ix]=split(lm?value.imag():value.real());
                b[4*ix]=float(value.real()); b[4*ix+1]=float(value.imag());
                b[4*ix+2]=float(deriv.imag()); b[4*ix+3]=float(sigma*sigma);
            }
            ctx.alloc(factors[t],16LL*K);
            ctx.alloc(dual[t],16LL*K);
        }
        ctx.alloc(factors[2],8LL*K);
        ctx.alloc(virial,6LL*K);
        ctx.alloc(position_force,3LL*N);

        ctx.alloc(energy,N);
    }
    void prepare(std::span<const int> types,std::span<const int> counts,std::span<const int> senders,
                 std::span<const int> neighbors,std::span<const double> xyz,std::span<const double> r) {
        auto& m=model;
        graph.allocate(ctx,N,int(r.size()),16);
        ctx.upload<int>(graph.elem,types);
        auto* edges=graph.edges.data<int>();
        auto* start=graph.start.data<int>();
        auto* geom=graph.geom.data();
        auto* y=graph.Y.data();
        auto* t=ctx.alloc<Split>(locations,r.size());
        auto* h=ctx.alloc<Split>(angles,16*r.size());
        start[0]=0;
        for(int i=0;i<N;++i) {
            if(types[i]<0 || types[i]>=m.num_elements || counts[i]<0 || counts[i]>graph.e-start[i])
                fail("invalid PolarMACE species or neighbour counts");
            start[i+1]=start[i]+counts[i];
            for(int e=start[i];e<start[i+1];++e) {
                if(senders[e]<0 || senders[e]>=N || neighbors[e]!=types[senders[e]])
                    fail("invalid PolarMACE edge");
                if(!(r[e]>=m.radial_spline_r_min && r[e]>0 && r[e]<=r_cut))
                    fail("edge distance outside PolarMACE spline range");
                int k=std::clamp(int((r[e]-m.radial_spline_r_min)/step),0,knots-1);
                edges[4*e]=i; edges[4*e+1]=senders[e]; edges[4*e+2]=k;
                edges[4*e+3]=types[i]*m.num_elements+neighbors[e];
                for(int d=0;d<3;++d) geom[4*e+d]=float(xyz[3*e+d]/r[e]);
                t[e]=split(r[e]-(m.radial_spline_r_min+k*step));
                geom[4*e+3]=t[e][0];
            }
        }
        if(start[N]!=graph.e) fail("inconsistent PolarMACE edge count");
        graph.invert();
        if(!graph.e) return;
        m.Y.resize(16*r.size()); m.Y_grad.resize(48*r.size());
        angular.compute_array_with_gradients(xyz.data(),xyz.size(),m.Y.data(),m.Y.size(),m.Y_grad.data(),m.Y_grad.size());
        for(size_t e=0;e<r.size();++e) for(int j=0;j<16;++j) {
            for(int d=0;d<3;++d) y[4*(16*e+j)+d]=float(m.Y_grad[(3*e+d)*16+j]);
            h[16*e+j]=split(m.Y[16*e+j]);
            y[4*(16*e+j)+3]=h[16*e+j][0];
        }
    }
    void compute(std::span<const int> types,std::span<const int> counts,std::span<const int> senders,
                 std::span<const int> neighbors,std::span<const double> xyz,std::span<const double> r,
                 std::span<const double> pos,std::span<const double> cell,double charge,double spin,
                 double* energies,double* edge_force,double* pos_force,double* W) override {
        @autoreleasepool {
            auto start=Clock::now();
            N=int(types.size());
            prepare(types,counts,senders,neighbors,xyz,r);
            reciprocal(pos,cell);
            profile["prepare_s"]+=std::chrono::duration<double>(Clock::now()-start).count();
            cursor=0;
            reverse.clear();
            ctx.begin();
            for(auto* b:{&graph.force,&position_force,&virial}) ctx.zero(*b);
            auto [h1,h2]=local();
            T rho=charges(h1,h2,charge,spin);
            for(auto it=reverse.rbegin();it!=reverse.rend();++it) (*it)();
            ctx.finish("polar_gpu_s");
            ++profile["calls"];
            ++profile[use_fft ? "fft_calls" : "direct_calls"];
            // Read the monopoles produced by spin_sum, not the requested charge.
            // Fields use compensated values, while energy and adjoints use rounded values.
            const auto* density=rho->compensated.data<Split>();
            const float* rounded=rho->value.data();
            double total=0.,rounded_total=0.;
            for(int i=0;i<N;++i) {
                energies[i]=model.atomic_energies[types[i]]+energy.data()[i];
                total+=double(density[4*i][0])+density[4*i][1];
                rounded_total+=rounded[4*i];
            }
            profile["total_charge"]=total;
            profile["rounded_total_charge"]=rounded_total;
            std::copy_n(graph.force.data(),xyz.size(),edge_force);
            std::copy_n(position_force.data(),3LL*N,pos_force);
            std::fill_n(W,6,0.);
            for(int k=0;k<K;++k) for(int d=0;d<6;++d) W[d]+=virial.data()[6*k+d];
            for(size_t e=0;e<r.size();++e) {
                auto* x=xyz.data()+3*e;
                auto* f=edge_force+3*e;
                for(int d=0;d<3;++d) W[d]+=x[d]*f[d];
                W[3]+=.5*(x[0]*f[1]+x[1]*f[0]);
                W[4]+=.5*(x[0]*f[2]+x[2]*f[0]);
                W[5]+=.5*(x[1]*f[2]+x[2]*f[1]);
            }
        }
    }
};
} // namespace
std::unique_ptr<PolarMetal> make_polar_metal(const std::string& path) {
    @autoreleasepool {return std::make_unique<Engine>(path);}
}
