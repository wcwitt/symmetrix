#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include "mace_foundation.hpp"
#include "mace_foundation_metal.hpp"
#include "mace_foundation_msl.hpp"

#include <chrono>
#include <cstdlib>
#include <cstring>

namespace mace_foundation {
namespace {
using Model = MACEFoundation<float>;
using Times = std::map<std::string, double>;
using Clock = std::chrono::steady_clock;
struct Params {
    int N, T, K;
    float inv_h;
    int parts, layer;
};
using Entry = MetalEntry;
static_assert(sizeof(Entry) == 8 && sizeof(MetalLocation) == 8 && sizeof(Params) == 24);

[[noreturn]] void fail(const std::string& what, NSError* error = nil) {
    throw std::runtime_error("MACEFoundation Metal: " + what +
                             (error ? ": " + std::string(error.localizedDescription.UTF8String) : ""));
}

struct Buffer {
    id<MTLBuffer> value = nil;

    bool reserve(id<MTLDevice> device, size_t bytes) {
        if (value && value.length >= bytes) return false;
        if (bytes > device.maxBufferLength) fail("buffer exceeds the device limit");
        value = [device newBufferWithLength:std::max<size_t>(bytes, 16) options:MTLResourceStorageModeShared];
        if (!value) fail("cannot allocate " + std::to_string(bytes) + " bytes");
        return true;
    }
    template<class V> void copy(id<MTLDevice> device, const V& v) {
        size_t bytes = v.size() * sizeof(typename V::value_type);
        reserve(device, bytes);
        if (bytes) std::memcpy(value.contents, v.data(), bytes);
    }
    template<class V> void take(id<MTLDevice> device, V& v) {
        copy(device, v);
        V{}.swap(v);
    }
    template<class T> T* data() { return static_cast<T*>(value.contents); }
};

template<class Sh> class Engine final : public MetalEngine {
    static constexpr int C = Sh::C, CN = Sh::CN;
    static constexpr int rows = Sh::gated ? 19 : 16;
    Buffer gateWeights[2], resWeights, res0, res1, tg, X[2];
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLCommandBuffer> commands;
    std::map<std::string, id<MTLComputePipelineState>> pipelines;
    std::map<std::tuple<int, int, int, bool>, MPSMatrixMultiplication*> products;
    std::map<std::tuple<const Buffer*, size_t, int, int>, MPSMatrix*> matrices;

    Buffer basis, radial, Q, W1, WA, W0, Wm, hBias, wh, wm, zBias, linear, nonlinear;
    Buffer elem, seg, start, pair, geom, loc, offsets, transpose;
    Buffer scratch, A0, A1, dA, M0, M1, H1, dH, dM0, dM1, scalar, partial, forces, energy;
    Buffer rho[2], inv[2], ds[2], corrections, zbl;
    bool scaled[2]{}, edge_terms = false;
    Params p{};
    float scale;
    int threads = 64;
    int groups = 0;
    bool profiling;
    std::vector<int> cursor;
    size_t max_bytes = 0;
    Times* times = nullptr;

    void submit(const char* name) {
        [commands commit];
        [commands waitUntilCompleted];
        if (commands.status != MTLCommandBufferStatusCompleted) fail("command buffer failed", commands.error);
        (*times)[name] += commands.GPUEndTime - commands.GPUStartTime;
        commands = nil;
    }
    void boundary(const char* name) {
        if (profiling) {
            submit(name);
            commands = [queue commandBuffer];
        }
    }
    // Optional diagnostic synchronisation before temporary storage is reused.
    template<class V> void check(const char* name, Buffer& buffer, const V& expected) {
        submit("gpu_verify_s");
        auto* actual = buffer.data<float>();
        double error = 0, magnitude = 0;
        for (size_t j = 0; j < expected.size(); ++j) {
            if (!std::isfinite(actual[j])) fail(std::string(name) + " is not finite");
            error = std::max(error, std::abs(double(actual[j]) - expected[j]));
            magnitude = std::max(magnitude, std::abs(double(expected[j])));
        }
        auto& value = (*times)[std::string("check_") + name];
        value = std::max(value, error / std::max(1., magnitude));
        if (value > 5e-4) fail(std::string(name) + " disagrees with CPU by " + std::to_string(value));
        commands = [queue commandBuffer];
    }
    void kernel(const char* name, size_t n, std::initializer_list<Buffer*> args) {
        auto state = pipelines.at(name);
        auto enc = [commands computeCommandEncoder];
        enc.label = [NSString stringWithUTF8String:name];
        [enc setComputePipelineState:state];
        [enc setBytes:&p length:sizeof(p) atIndex:0];
        NSUInteger index = 1;
        for (auto* b : args)
            [enc setBuffer:b->value offset:0 atIndex:index++];
        if (std::strcmp(name, "readout") == 0) [enc setBytes:&scale length:sizeof(scale) atIndex:index];
        NSUInteger width = std::min<NSUInteger>(threads, state.maxTotalThreadsPerThreadgroup);
        [enc dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(width, 1, 1)];
        [enc endEncoding];
    }
    MPSMatrix* matrix(Buffer& b, size_t off, int rows, int cols) {
        auto& mat = matrices[{&b, off, rows, cols}];
        if (!mat) {
            auto desc = [MPSMatrixDescriptor matrixDescriptorWithRows:rows
                                                              columns:cols
                                                             rowBytes:sizeof(float) * cols
                                                             dataType:MPSDataTypeFloat32];
            mat = [[MPSMatrix alloc] initWithBuffer:b.value offset:off * sizeof(float) descriptor:desc];
        }
        return mat;
    }
    // For the adjoint multiply by the transpose of the same row-major weight.
    void gemm(int m, int n, int k, Buffer& x, size_t xo, Buffer& weight, size_t wo, Buffer& y, size_t yo, bool adj) {
        auto& op = products[{m, n, k, adj}];
        if (!op)
            op = [[MPSMatrixMultiplication alloc] initWithDevice:device
                                                   transposeLeft:NO
                                                  transposeRight:adj
                                                      resultRows:m
                                                   resultColumns:n
                                                 interiorColumns:k
                                                           alpha:1
                                                            beta:0];
        [op encodeToCommandBuffer:commands
                       leftMatrix:matrix(x, xo, m, k)
                      rightMatrix:matrix(weight, wo, adj ? n : k, adj ? k : n)
                     resultMatrix:matrix(y, yo, m, n)];
    }
    void project0(const Model& a, bool adj) {
        for (int l = 0; l < 4; ++l)
            for (const auto& [b, e, t] : a.segments) {
                const long row0 = long(p.N) * l * l + long(b) * (2 * l + 1);
                const int m = (e - b) * (2 * l + 1), k = a.K0, w = Sh::width(l);
                const long off = q_off<Sh>(k, t, l), y = a_off<Sh>(l, row0, p.N);
                if (adj)
                    gemm(m, k, w, dA, y, Q, off, scratch, row0 * k, true);
                else
                    gemm(m, w, k, scratch, row0 * k, Q, off, A0, y, false);
            }
    }
    void project1(const Model& a, bool adj) {
        for (int l = 0; l < 4; ++l) {
            const int m = p.N * (2 * l + 1), k = Sh::num_e(l) * C, w = Sh::width(l);
            const long x = long(p.N) * Sh::lme_offset(l) * C, y = a_off<Sh>(l, long(p.N) * l * l, p.N);
            if (adj)
                gemm(m, k, w, dA, y, WA, a.A1_weights_offset[l], scratch, x, true);
            else
                gemm(m, w, k, scratch, x, WA, a.A1_weights_offset[l], A1, y, false);
        }
    }
    void hidden(bool adj) {
        for (int l = 0; l <= Sh::L_max; ++l) {
            const long row = long(p.N) * l * l;
            if (adj)
                gemm(p.N * (2 * l + 1), CN, C, dH, row * C, W1, l * CN * C, dM0, row * CN, true);
            else
                gemm(p.N * (2 * l + 1), C, CN, M0, row * CN, W1, l * CN * C, H1, row * C, false);
        }
    }

    // In the gated preset the second residual is a projection of H1.
    // Its adjoint consumes the unscaled gate gradients, before density_adjoint.
    void residual(bool adj) {
        for (int l = 0; l <= Sh::L_max; ++l) {
            const int m = p.N * (2 * l + 1), w = Sh::width(l);
            const long row = long(p.N) * l * l, y = a_off<Sh>(l, row, p.N), off = r_off<Sh>(l);
            if (adj)
                gemm(m, C, w, dA, y, resWeights, off, dH, row * C, true);
            else
                gemm(m, w, C, H1, row * C, resWeights, off, res1, y, false);
        }
    }
    void gate(int layer, bool adj) {
        p.layer = layer;
        auto* x = layer ? &A1 : &A0;
        auto* b = layer ? &res1 : &res0;
        if (!adj) {
            if (layer) residual(false);
            kernel("gate_forward", size_t(p.N) * CN, {&elem, x, b, &tg});
        }
        // dA is sized for 19 rows. Reuse its first 16 for dX until
        // the transpose projection has produced dtg.
        for (int l = 0; l < 4; ++l) {
            const long off = long(p.N) * l * l * CN;
            gemm(p.N * (2 * l + 1), CN, CN, adj ? dA : tg, off, gateWeights[layer], l * CN * CN, adj ? tg : X[layer],
                 off, adj);
        }
        if (adj) {
            kernel("gate_adjoint", size_t(p.N) * CN, {&elem, x, b, &tg, &dA});
            if (layer) residual(true);
        }
    }
    void prepare(Model& a) {
        const size_t n = a.N, e = a.start.back(), nc = n * CN;
        if (p.N != a.N) {
            matrices.clear();
            products.clear();
            p.N = a.N;
        }
        elem.copy(device, a.elem);
        start.copy(device, a.start);
        seg.copy(device, a.seg);
        pair.copy(device, a.row_pair);
        geom.copy(device, a.geometry);
        offsets.reserve(device, (n + 1) * sizeof(int));
        transpose.reserve(device, e * sizeof(Entry));
        auto* off = offsets.data<int>();
        auto* entries = transpose.data<Entry>();
        sender_start = off;
        sender_edges = entries;
        std::fill_n(off, n + 1, 0);
        for (size_t j = 0; j < e; ++j)
            ++off[a.row_pair[2 * j] + 1];
        for (size_t j = 1; j <= n; ++j)
            off[j] += off[j - 1];
        cursor.assign(off, off + n);
        for (int i = 0; i < a.N; ++i)
            for (int j = a.start[i]; j < a.start[i + 1]; ++j)
                entries[cursor[a.row_pair[2 * j]]++] = {j, i};

        // Phi0, Phi1 and their adjoints never overlap. Likewise dA0 and dA1.
        scratch.reserve(device, n * std::max(16 * a.K0, Sh::num_lme * C) * sizeof(float));
        for (Buffer* b : {&A0, &A1, &dA})
            b->reserve(device, nc * rows * sizeof(float));
        for (Buffer* b : {&M0, &dM0})
            b->reserve(device, nc * Sh::num_LM * sizeof(float));
        for (Buffer* b : {&H1, &dH})
            b->reserve(device, n * C * Sh::num_LM * sizeof(float));
        if constexpr (Sh::gated) {
            for (Buffer* b : {&tg, &X[0], &X[1]})
                b->reserve(device, nc * 16 * sizeof(float));
            res1.reserve(device, nc * (Sh::num_LM + 3) * sizeof(float));
        }
        for (Buffer* b : {&M1, &dM1, &scalar})
            b->reserve(device, nc * sizeof(float));
        energy.reserve(device, n * sizeof(float));
        if (edge_terms)
            for (int l = 0; l < 2; ++l) {
                inv[l].reserve(device, n * sizeof(float));
                ds[l].reserve(device, n * sizeof(float));
            }
        partial.reserve(device, e * (C / 32) * 3 * sizeof(float));
        forces.reserve(device, e * 3 * sizeof(float));
        a.node_energies.resize(n);
    }

  public:
    explicit Engine(Model& a, Times& stats) {
        if (a.ordered != Sh::gated || (a.NB != 32 && a.NB != 64 && a.NB != 96))
            fail("incompatible pair ordering or radial basis width for this preset");
        stats["tensor_product_paths"] = Sh::num_paths;
        stats["angular_terms"] = Sh::num_terms;
        stats["feature_rows"] = Sh::num_lme;
        device = MTLCreateSystemDefaultDevice();
        if (!device || !device.hasUnifiedMemory || !MPSSupportsMTLDevice(device))
            fail("requires an Apple GPU with unified memory and Metal Performance Shaders");
        queue = [device newCommandQueue];
        if (!queue) fail("cannot create a command queue");
        const char* prof = std::getenv("SYMMETRIX_METAL_PROFILE");
        profiling = prof && std::string(prof) == "1";
        if (const char* s = std::getenv("SYMMETRIX_METAL_THREADS")) {
            threads = std::atoi(s);
            if (threads < 32 || threads > 1024 || threads % 32)
                fail("threads must be a multiple of 32 from 32 to 1024");
        }
        auto t = Clock::now();
        p = {0, a.num_elements, a.K, float(1 / a.h), 0, 0};
        // Retain the split implementation for existing receiver-partition
        // sweeps. Unset SYMMETRIX_METAL_PARTS selects the grouped kernels.
        if (const char* s = std::getenv("SYMMETRIX_METAL_PARTS")) {
            p.parts = std::atoi(s);
            if (p.parts < 1 || p.parts > 16) fail("receiver partitions must be between 1 and 16");
        }
        const char* mode = std::getenv("SYMMETRIX_METAL_CONVOLUTION");
        const std::string choice = mode ? mode : "auto";
        if (choice != "auto" && choice != "classic" && choice != "factored")
            fail("SYMMETRIX_METAL_CONVOLUTION must be auto, classic or factored");
        const bool factored = !p.parts && (choice == "factored" || (choice == "auto" && Sh::L_max == 1));
        groups = p.parts ? 0 : reverse_groups<Sh>(factored);
        stats["reverse_groups"] = groups;
        stats["factored_convolution"] = factored;
        auto source = metal_source<Sh>(a.NB, p.parts != 0, factored);
        NSError* err = nil;
        auto options = [MTLCompileOptions new];
#if __MAC_OS_X_VERSION_MIN_REQUIRED >= 150000
        options.mathMode = MTLMathModeSafe;
#else
        options.fastMathEnabled = NO;
#endif
        auto lib = [device newLibraryWithSource:[NSString stringWithUTF8String:source.c_str()]
                                        options:options
                                          error:&err];
        if (!lib) fail("compiling kernels", err);
        auto compile = [&](const char* name) {
            auto fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
            if (!fn) fail(std::string("missing kernel ") + name);
            auto state = [device newComputePipelineStateWithFunction:fn error:&err];
            if (!state) fail(name, err);
            if (state.threadExecutionWidth != 32) fail("these kernels require 32-lane SIMD groups");
            pipelines[name] = state;
        };
        for (const char* name : {"phi0", "rev0", "bias", "readout", "tree0", "tree1", "adj0", "adj1", "phi1"})
            compile(name);
        if (p.parts) {
            compile("receiver");
            compile("sender");
        } else
            for (int j = 0; j < groups; ++j)
                compile(("reverse" + std::to_string(j)).c_str());
        if constexpr (Sh::gated) {
            compile("gate_forward");
            compile("gate_adjoint");
        }
        scaled[0] = !a.A0_splines.empty();
        scaled[1] = !a.A1_splines.empty();
        edge_terms = scaled[0] || scaled[1] || a.has_zbl;
        if (scaled[0] || scaled[1]) {
            compile("density_forward");
            compile("density_adjoint");
        }
        if (edge_terms) compile("edge_terms");
        stats["compile_s"] = std::chrono::duration<double>(Clock::now() - t).count();
        stats["threads_per_group"] = threads;
        stats["receiver_partitions"] = p.parts;
        scale = a.readout_2_scale_factor;
        if (a.H1_bias.empty()) a.H1_bias.resize(p.T * C);
        if constexpr (Sh::gated) {
            gateWeights[0].take(device, a.linear_2_0.w);
            gateWeights[1].take(device, a.linear_2_1.w);
            resWeights.take(device, a.residual_1_weights.w);
            res0.take(device, a.residual_0);
        }
        if (edge_terms) {
            std::array<float, 7> opt{float(scaled[0]), float(scaled[1])};
            if (a.has_zbl) {
                opt[2] = float(a.zbl_p);
                std::copy_n(a.zbl_c, 4, opt.begin() + 3);
                // ZBL is symmetric even when the learned pair tables are ordered.
                if (a.ordered) {
                    auto packed = a.zbl;
                    for (int i = 0; i < p.T; ++i)
                        for (int j = 0; j < p.T; ++j)
                            std::copy_n(packed.data() + 3 * pair_index(i, j, p.T), 3, a.zbl.data() + 3 * (i * p.T + j));
                }
            }
            corrections.copy(device, opt);
            zbl.take(device, a.zbl);
            rho[0].take(device, a.A0_splines);
            rho[1].take(device, a.A1_splines);
        }
        basis.take(device, a.basis);
        if constexpr (Sh::L_max == 2) {
            // With 17 paths, co-locating the four cubic coefficients per
            // channel improves locality in both directions of convolution.
            constexpr size_t F = C * Sh::num_paths;
            radial.reserve(device, a.R1.size() * sizeof(float));
            auto* coeff = radial.data<float>();
            for (size_t b = 0; b < a.R1.size(); b += 4 * F)
                for (size_t j = 0; j < F; ++j)
                    for (size_t k = 0; k < 4; ++k)
                        coeff[b + 4 * j + k] = a.R1[b + k * F + j];
            decltype(a.R1){}.swap(a.R1);
        } else
            radial.take(device, a.R1);
        Q.take(device, a.Q.w);
        WA.take(device, a.A1_weights.w);
        W1.take(device, a.H1_weights.w);
        W0.take(device, a.M0_weights);
        Wm.take(device, a.M1_weights);
        hBias.take(device, a.H1_bias);
        wh.take(device, a.z_weights_for_M0);
        wm.take(device, a.z_weights_for_M1);
        zBias.take(device, a.z_bias);
        linear.take(device, a.readout_1_weights_for_M0);
        nonlinear.take(device, a.readout_2_weights_2);
    }
    MetalLocation* locations(size_t edges) override {
        loc.reserve(device, edges * sizeof(MetalLocation));
        return loc.data<MetalLocation>();
    }
    const float* run(Model& a, Times& stats) override {
        @autoreleasepool {
            times = &stats;
            auto t = Clock::now();
            prepare(a);
            stats["stage_graph_s"] += std::chrono::duration<double>(Clock::now() - t).count();
            const size_t n = p.N;
            commands = [queue commandBuffer];
            kernel("phi0", n * p.T * a.NB, {&elem, &seg, &geom, &loc, &basis, &scratch});
            if (reference) check("Phi0", scratch, reference->Phi0);
            project0(a, false);
            if (scaled[0]) kernel("density_forward", n * 32, {&start, &pair, &loc, &rho[0], &A0, &inv[0]});
            if constexpr (Sh::gated) gate(0, false);
            kernel("tree0", n * CN, {&elem, Sh::gated ? &X[0] : &A0, &W0, &M0});
            if (reference) check("M0", M0, reference->M0);
            hidden(false);
            kernel("bias", n * C, {&elem, &hBias, &H1});
            if (reference) check("H1", H1, reference->H1);
            boundary("gpu_first_s");

            kernel("phi1", n * C, {&start, &pair, &geom, &loc, &radial, &H1, &scratch, &dH, &partial, &transpose});
            if (reference) check("Phi1", scratch, reference->Phi1);
            boundary("gpu_forward_convolution_s");
            project1(a, false);
            if (scaled[1]) kernel("density_forward", n * 32, {&start, &pair, &loc, &rho[1], &A1, &inv[1]});
            if constexpr (Sh::gated) gate(1, false);
            kernel("tree1", n * CN, {&elem, Sh::gated ? &X[1] : &A1, &Wm, &M1});
            if (reference) check("M1", M1, reference->M1);
            boundary("gpu_second_s");

            kernel("readout", n * 32, {&elem, &M0, &M1, &wh, &wm, &zBias, &linear, &nonlinear, &energy, &scalar, &dM1});
            if (reference) check("M1_adj", dM1, reference->M1_adj);
            boundary("gpu_readout_s");

            kernel("adj1", n * CN, {&elem, Sh::gated ? &X[1] : &A1, &Wm, &dA, &dM1, &scalar});
            if constexpr (Sh::gated) gate(1, true);
            if (scaled[1]) kernel("density_adjoint", n * 32, {&A1, &dA, &inv[1], &ds[1]});
            if (reference) check("A1_adj", dA, reference->A1_adj);
            project1(a, true);
            if (reference) check("dPhi1", scratch, reference->dPhi1);
            if (p.parts) {
                kernel("receiver", n * C * p.parts,
                       {&start, &pair, &geom, &loc, &radial, &H1, &scratch, &dH, &partial, &transpose});
                boundary("gpu_reverse_receiver_s");
                kernel("sender", n * C,
                       {&offsets, &pair, &geom, &loc, &radial, &H1, &scratch, &dH, &partial, &transpose});
                boundary("gpu_reverse_sender_s");
            } else {
                boundary("gpu_reverse_projection_s");
                for (int j = 0; j < groups; ++j)
                    kernel(("reverse" + std::to_string(j)).c_str(), n * C,
                           {&offsets, &pair, &geom, &loc, &radial, &H1, &scratch, &dH, &partial, &transpose});
                boundary("gpu_reverse_convolution_s");
            }
            if (reference) check("H1_adj", dH, reference->H1_adj);
            hidden(true);
            kernel("adj0", n * CN, {&elem, Sh::gated ? &X[0] : &A0, &W0, &dA, &dM0, &scalar});
            if constexpr (Sh::gated) gate(0, true);
            if (scaled[0]) kernel("density_adjoint", n * 32, {&A0, &dA, &inv[0], &ds[0]});
            if (reference) check("A0_adj", dA, reference->A0_adj);
            project0(a, true);
            if (reference) check("Phi0_adj", scratch, reference->Phi0_adj);
            kernel("rev0", n * p.T * 32, {&elem, &seg, &geom, &loc, &basis, &scratch, &partial, &forces});
            if (edge_terms)
                kernel("edge_terms", n * 32,
                       {&start, &pair, &geom, &loc, &corrections, &zbl, &rho[0], &rho[1], &ds[0], &ds[1], &forces,
                        &energy});
            if (reference) check("edge_forces", forces, reference->edge_forces);
            submit(profiling ? "gpu_reverse_first_s" : "gpu_s");
            for (size_t i = 0; i < n; ++i)
                a.node_energies[i] = a.atomic_energies[a.elem[i]] + double(energy.data<float>()[i]);
            max_bytes = std::max<size_t>(max_bytes, device.currentAllocatedSize);
            stats["peak_metal_allocated_bytes"] = double(max_bytes);
            return forces.data<float>();
        }
    }
};
} // namespace

std::unique_ptr<MetalEngine> make_metal(Model& a, Times& stats) {
    @autoreleasepool {
        std::unique_ptr<MetalEngine> engine;
        if (!with_preset(a.num_channels, a.L_max, a.num_channels_node,
                         [&](auto sh) { engine = std::make_unique<Engine<decltype(sh)>>(a, stats); }))
            fail("unsupported MACEFoundation preset");
        return engine;
    }
}
} // namespace mace_foundation
