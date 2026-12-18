#pragma once
// Shared native Metal runtime for the two ASE evaluators. Each instance owns one
// queue and retains its buffers, shader pipelines and MPS operators across steps.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace symmetrix_metal {
using Stats = std::map<std::string, double>;
using Clock = std::chrono::steady_clock;

[[noreturn]] inline void fail(const std::string& msg, NSError* err = nil) {
    throw std::runtime_error("Symmetrix Metal: " + msg +
                             (err ? ": " + std::string(err.localizedDescription.UTF8String) : ""));
}

struct Buffer {
    id<MTLBuffer> object = nil;
    template<class T = float> T* data() const { return static_cast<T*>(object.contents); }
};

class Context {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLCommandBuffer> commands = nil;
    std::map<std::string, id<MTLComputePipelineState>> pipelines;
    std::map<std::tuple<int, int, int, bool, bool>, MPSMatrixMultiplication*> products;
    Stats& stats;
    bool profiling = false;
    double profiled_seconds = 0;

  public:
    explicit Context(Stats& profile) : stats(profile) {
        if (const char* s = std::getenv("SYMMETRIX_METAL_PROFILE")) profiling = std::string(s) == "1";
        device = MTLCreateSystemDefaultDevice();
        if (!device || !device.hasUnifiedMemory || !MPSSupportsMTLDevice(device))
            fail("requires an Apple GPU with unified memory and Metal Performance Shaders");
        queue = [device newCommandQueue];
        if (!queue) fail("cannot create command queue");
    }
    Context(const std::string& src, Stats& profile) : Context(profile) { compile(src); }
    void compile(const std::string& src) {
        auto t = Clock::now();
        NSError* err = nil;
        auto options = [MTLCompileOptions new];
#if __MAC_OS_X_VERSION_MIN_REQUIRED >= 150000
        options.mathMode = MTLMathModeSafe;
#else
        options.fastMathEnabled = NO;
#endif
        auto lib = [device newLibraryWithSource:[NSString stringWithUTF8String:src.c_str()] options:options error:&err];
        if (!lib) fail("compiling shaders", err);
        for (NSString* key in lib.functionNames) {
            auto fn = [lib newFunctionWithName:key];
            auto op = [device newComputePipelineStateWithFunction:fn error:&err];
            if (!op) fail(key.UTF8String, err);
            if (op.threadExecutionWidth != 32) fail("expected 32-lane SIMD groups");
            pipelines[key.UTF8String] = op;
        }
        stats["pipelines"] = pipelines.size();
        stats["compile_s"] = std::chrono::duration<double>(Clock::now() - t).count();
    }
    size_t max_threads(const char* name) const { return pipelines.at(name).maxTotalThreadsPerThreadgroup; }
    size_t max_buffer_length() const { return device.maxBufferLength; }
    template<class T = float> T* alloc(Buffer& b, size_t count) {
        if (count > device.maxBufferLength / sizeof(T)) fail("buffer exceeds device limit");
        const size_t bytes = std::max<size_t>(16, count * sizeof(T));
        if (!b.object || b.object.length < bytes) {
            b.object = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
            if (!b.object) fail("allocation of " + std::to_string(bytes) + " bytes failed");
        }
        return b.data<T>();
    }
    template<class T = float, class V> void upload(Buffer& b, const V& src) {
        std::copy(src.begin(), src.end(), alloc<T>(b, src.size()));
    }
    void begin() {
        commands = [queue commandBuffer];
        if (!commands) fail("cannot acquire a command buffer");
    }
    double submit(const char* key) {
        [commands commit];
        [commands waitUntilCompleted];
        if (commands.status != MTLCommandBufferStatusCompleted) fail(key, commands.error);
        double seconds = commands.GPUEndTime - commands.GPUStartTime;
        ++stats["submissions"];
        stats["peak_metal_bytes"] = std::max(stats["peak_metal_bytes"], double(device.currentAllocatedSize));
        commands = nil;
        return seconds;
    }
    void finish(const char* key) {
        stats[key] += profiled_seconds + submit(key);
        profiled_seconds = 0;
    }
    // Profiling deliberately synchronizes between phases. Normal inference
    // uses one submission for the entire forward and reverse pass.
    void boundary(const char* name) {
        if (!profiling) return;
        double seconds = submit(name);
        stats[name] += seconds;
        profiled_seconds += seconds;
        begin();
    }
    void zero(Buffer& b, size_t bytes = 0) {
        if (bytes > b.object.length) fail("clear exceeds buffer length");
        auto enc = [commands blitCommandEncoder];
        [enc fillBuffer:b.object range:NSMakeRange(0, bytes ? bytes : b.object.length) value:0];
        [enc endEncoding];
    }
    template<class P, class Buffers = std::initializer_list<const Buffer*>>
    void kernel(const char* name, size_t count, const P& p, const Buffers& buffers) {
        if (!count) return;
        if (count > UINT32_MAX) fail("dispatch too large");
        auto pipeline = pipelines.at(name);
        auto enc = [commands computeCommandEncoder];
        enc.label = [NSString stringWithUTF8String:name];
        [enc setComputePipelineState:pipeline];
        [enc setBytes:&p length:sizeof(p) atIndex:0];
        int index = 1;
        for (auto b : buffers) {
            if (!b->object) fail("missing buffer in " + std::string(name));
            [enc setBuffer:b->object offset:0 atIndex:index++];
        }
        [enc dispatchThreads:MTLSizeMake(count, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(std::min<NSUInteger>(128, pipeline.maxTotalThreadsPerThreadgroup), 1, 1)];
        [enc endEncoding];
    }
    MPSMatrix* matrix(const Buffer& b, size_t offset, int m, int n, int stride) {
        if (!stride) stride = n;
        if (stride < n || offset + size_t(m - 1) * stride + n > b.object.length / sizeof(float))
            fail("incompatible matrix dimensions");
        auto d = [MPSMatrixDescriptor matrixDescriptorWithRows:m
                                                       columns:n
                                                      rowBytes:stride * sizeof(float)
                                                      dataType:MPSDataTypeFloat32];
        return [[MPSMatrix alloc] initWithBuffer:b.object offset:offset * sizeof(float) descriptor:d];
    }
    // Row-major X W or X W^T. The latter reuses the original weights in reverse.
    void gemm(int m, int n, int k, const Buffer& x, size_t xo, const Buffer& w, const Buffer& y, size_t yo,
              bool adj = false, bool add = false, int ldx = 0, int ldy = 0) {
        if (!m || !n || !k) return;
        auto& op = products[{m, n, k, adj, add}];
        if (!op)
            op = [[MPSMatrixMultiplication alloc] initWithDevice:device
                                                   transposeLeft:NO
                                                  transposeRight:adj
                                                      resultRows:m
                                                   resultColumns:n
                                                 interiorColumns:k
                                                           alpha:1
                                                            beta:add ? 1 : 0];
        [op encodeToCommandBuffer:commands
                       leftMatrix:matrix(x, xo, m, k, ldx)
                      rightMatrix:matrix(w, 0, adj ? n : k, adj ? k : n, 0)
                     resultMatrix:matrix(y, yo, m, n, ldy)];
    }
};
} // namespace symmetrix_metal
