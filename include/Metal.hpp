// Metal.hpp — a small, pure-C++ facade over the Metal compute stack.
//
// Apple Silicon has unified memory, so every buffer is allocated with shared
// storage and `host()` hands back a directly addressable pointer: there is no
// staging copy anywhere in this codebase.
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <initializer_list>

namespace curvnet::gpu {

// Opaque buffer handle. A distinct type so that Arg's overload set can tell a
// buffer apart from an inline scalar parameter block.
struct Buf {
    int id = -1;
    bool valid() const { return id >= 0; }
};

// A kernel argument: either a device buffer or a small parameter block passed by
// value. Parameter blocks must outlive the dispatch call (they always do when
// constructed in the argument list of the call itself).
struct Arg {
    Buf         buf;
    const void* data = nullptr;
    size_t      size = 0;

    Arg(Buf b) : buf(b) {}
    template <typename T>
    Arg(const T& v) : data(&v), size(sizeof(T)) {}
};

class Context {
public:
    static Context& get();

    std::string deviceName() const;

    // --- memory -----------------------------------------------------------
    Buf    alloc(size_t bytes, const char* label = nullptr);
    void   release(Buf b);
    float* host(Buf b);                 // direct CPU pointer (shared storage)
    const float* host(Buf b) const;
    size_t bytes(Buf b) const;

    // --- command submission ------------------------------------------------
    // A "pass" is one command buffer. Encoders opened inside it are either
    // serial (each dispatch waits on the previous) or concurrent (dispatches may
    // overlap; the caller guarantees they touch disjoint memory).
    void begin();
    void openSerial();
    void openConcurrent();
    void closeEncoder();
    void commitAndWait();

    // Non-uniform thread dispatch (grid is exact; kernels bounds-check).
    void dispatch1D(const char* kernel, uint32_t n, std::initializer_list<Arg> args);
    void dispatch2D(const char* kernel, uint32_t nx, uint32_t ny, std::initializer_list<Arg> args);

    // Fully populated threadgroups of 256 lanes, for kernels that perform
    // threadgroup-wide reductions.
    void dispatchGroups(const char* kernel, uint32_t gx, uint32_t gy,
                        std::initializer_list<Arg> args);

    static constexpr uint32_t kThreadgroup = 256;

private:
    Context();
    ~Context();
    Context(const Context&) = delete;
    Context& operator=(const Context&) = delete;
    struct Impl;
    Impl* p_;
};

// Convenience: fill a buffer with a constant.
void fillBuffer(Buf b, float value, uint32_t n);

} // namespace curvnet::gpu
