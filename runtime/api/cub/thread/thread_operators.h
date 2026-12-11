#pragma once
// CuMetal CUB shim: standard thread-level binary operators.

#include <cuda_runtime.h>

namespace cub {

struct Equality {
    template <typename T>
    __host__ __device__ __forceinline__ bool operator()(const T& a, const T& b) const {
        return a == b;
    }
};

struct Inequality {
    template <typename T>
    __host__ __device__ __forceinline__ bool operator()(const T& a, const T& b) const {
        return a != b;
    }
};

struct Sum {
    template <typename T>
    __host__ __device__ __forceinline__ T operator()(const T& a, const T& b) const {
        return a + b;
    }
};

struct Difference {
    template <typename T>
    __host__ __device__ __forceinline__ T operator()(const T& a, const T& b) const {
        return a - b;
    }
};

struct Min {
    template <typename T>
    __host__ __device__ __forceinline__ T operator()(const T& a, const T& b) const {
        return (b < a) ? b : a;
    }
};

struct Max {
    template <typename T>
    __host__ __device__ __forceinline__ T operator()(const T& a, const T& b) const {
        return (b < a) ? a : b;
    }
};

}  // namespace cub
