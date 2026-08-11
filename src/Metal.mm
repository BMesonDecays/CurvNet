// Metal.mm — Objective-C++ implementation of the compute facade.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "Metal.hpp"
#include "../shaders/Params.h"

#include <vector>
#include <unordered_map>
#include <string>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <cstdio>

namespace curvnet::gpu {

namespace {

std::string readFile(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot read " + path);
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

} // namespace

struct Context::Impl {
    id<MTLDevice>              device = nil;
    id<MTLCommandQueue>        queue  = nil;
    id<MTLLibrary>             lib    = nil;
    std::unordered_map<std::string, id<MTLComputePipelineState>> pipes;

    std::vector<id<MTLBuffer>> buffers;
    std::vector<int>           freeList;

    id<MTLCommandBuffer>        cmd = nil;
    id<MTLComputeCommandEncoder> enc = nil;

    id<MTLComputePipelineState> pipeline(const std::string& name) {
        auto it = pipes.find(name);
        if (it != pipes.end()) return it->second;

        NSString* n = [NSString stringWithUTF8String:name.c_str()];
        id<MTLFunction> fn = [lib newFunctionWithName:n];
        if (!fn) throw std::runtime_error("no such Metal kernel: " + name);
        NSError* err = nil;
        id<MTLComputePipelineState> ps = [device newComputePipelineStateWithFunction:fn error:&err];
        [fn release];
        if (!ps) {
            std::string msg = err ? err.localizedDescription.UTF8String : "unknown error";
            throw std::runtime_error("pipeline creation failed for " + name + ": " + msg);
        }
        pipes.emplace(name, ps);
        return ps;
    }

    void bind(std::initializer_list<Arg> args) {
        int i = 0;
        for (const Arg& a : args) {
            if (a.buf.valid()) {
                [enc setBuffer:buffers[a.buf.id] offset:0 atIndex:i];
            } else {
                [enc setBytes:a.data length:a.size atIndex:i];
            }
            ++i;
        }
    }
};

Context::Context() : p_(new Impl) {
    @autoreleasepool {
        p_->device = MTLCreateSystemDefaultDevice();
        if (!p_->device) throw std::runtime_error("no Metal device available");
        [p_->device retain];

        p_->queue = [p_->device newCommandQueue];
        if (!p_->queue) throw std::runtime_error("cannot create Metal command queue");

        // The offline `metal` compiler is an optional Xcode component and is
        // often not installed; the runtime compiler always is. Params.h is
        // prepended so the struct layouts are shared with the C++ side.
        const std::string dir = CURVNET_SHADER_DIR;
        const std::string src = readFile(dir + "/Params.h") + "\n" + readFile(dir + "/kernels.metal");

        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        opts.fastMathEnabled = NO;   // keep gradient checks reproducible

        NSError* err = nil;
        p_->lib = [p_->device newLibraryWithSource:[NSString stringWithUTF8String:src.c_str()]
                                           options:opts
                                             error:&err];
        [opts release];
        if (!p_->lib) {
            std::string msg = err ? err.localizedDescription.UTF8String : "unknown error";
            throw std::runtime_error("Metal shader compilation failed:\n" + msg);
        }
    }
}

Context::~Context() { delete p_; }

Context& Context::get() {
    static Context ctx;
    return ctx;
}

std::string Context::deviceName() const {
    return std::string(p_->device.name.UTF8String);
}

Buf Context::alloc(size_t bytes, const char* label) {
    if (bytes == 0) bytes = 4;
    id<MTLBuffer> b = [p_->device newBufferWithLength:bytes
                                              options:MTLResourceStorageModeShared];
    if (!b) throw std::runtime_error("Metal buffer allocation failed");
    if (label) b.label = [NSString stringWithUTF8String:label];
    std::memset(b.contents, 0, bytes);

    Buf h;
    if (!p_->freeList.empty()) {
        h.id = p_->freeList.back();
        p_->freeList.pop_back();
        p_->buffers[h.id] = b;
    } else {
        h.id = static_cast<int>(p_->buffers.size());
        p_->buffers.push_back(b);
    }
    return h;
}

void Context::release(Buf b) {
    if (!b.valid() || b.id >= static_cast<int>(p_->buffers.size())) return;
    [p_->buffers[b.id] release];
    p_->buffers[b.id] = nil;
    p_->freeList.push_back(b.id);
}

float* Context::host(Buf b) {
    return static_cast<float*>(p_->buffers[b.id].contents);
}
const float* Context::host(Buf b) const {
    return static_cast<const float*>(p_->buffers[b.id].contents);
}
size_t Context::bytes(Buf b) const {
    return static_cast<size_t>(p_->buffers[b.id].length);
}

void Context::begin() {
    p_->cmd = [p_->queue commandBuffer];
    [p_->cmd retain];
}

void Context::openSerial() {
    p_->enc = [p_->cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
    [p_->enc retain];
}

void Context::openConcurrent() {
    p_->enc = [p_->cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    [p_->enc retain];
}

void Context::closeEncoder() {
    if (p_->enc) {
        [p_->enc endEncoding];
        [p_->enc release];
        p_->enc = nil;
    }
}

void Context::commitAndWait() {
    closeEncoder();
    [p_->cmd commit];
    [p_->cmd waitUntilCompleted];
    if (p_->cmd.status == MTLCommandBufferStatusError) {
        NSError* e = p_->cmd.error;
        std::string msg = e ? e.localizedDescription.UTF8String : "unknown";
        [p_->cmd release];
        p_->cmd = nil;
        throw std::runtime_error("Metal command buffer error: " + msg);
    }
    [p_->cmd release];
    p_->cmd = nil;
}

void Context::dispatch1D(const char* kernel, uint32_t n, std::initializer_list<Arg> args) {
    if (n == 0) return;
    id<MTLComputePipelineState> ps = p_->pipeline(kernel);
    [p_->enc setComputePipelineState:ps];
    p_->bind(args);
    const NSUInteger w = std::min<NSUInteger>(ps.maxTotalThreadsPerThreadgroup, 256);
    [p_->enc dispatchThreads:MTLSizeMake(n, 1, 1)
       threadsPerThreadgroup:MTLSizeMake(w, 1, 1)];
}

void Context::dispatch2D(const char* kernel, uint32_t nx, uint32_t ny,
                         std::initializer_list<Arg> args) {
    if (nx == 0 || ny == 0) return;
    id<MTLComputePipelineState> ps = p_->pipeline(kernel);
    [p_->enc setComputePipelineState:ps];
    p_->bind(args);
    NSUInteger tx = std::min<NSUInteger>(nx, 32);
    NSUInteger ty = std::min<NSUInteger>(ps.maxTotalThreadsPerThreadgroup / tx, ny);
    if (ty == 0) ty = 1;
    [p_->enc dispatchThreads:MTLSizeMake(nx, ny, 1)
       threadsPerThreadgroup:MTLSizeMake(tx, ty, 1)];
}

void Context::dispatchGroups(const char* kernel, uint32_t gx, uint32_t gy,
                             std::initializer_list<Arg> args) {
    if (gx == 0 || gy == 0) return;
    id<MTLComputePipelineState> ps = p_->pipeline(kernel);
    [p_->enc setComputePipelineState:ps];
    p_->bind(args);
    // Reduction kernels require every threadgroup to be fully populated.
    [p_->enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1)
            threadsPerThreadgroup:MTLSizeMake(kThreadgroup, 1, 1)];
}

void fillBuffer(Buf b, float value, uint32_t n) {
    EltP p{}; p.n = n; p.a = value;
    Context::get().dispatch1D("fill", n, {b, p});
}

} // namespace curvnet::gpu
