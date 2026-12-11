#pragma once
// CuMetal CUB shim: BlockExchange — data rearrangement between threads.

#include <cuda_runtime.h>
#include <cstring>

namespace cub {

template <typename T, int BLOCK_DIM_X, int ITEMS_PER_THREAD,
          bool WARP_TIME_SLICING = false, int BLOCK_DIM_Y = 1, int BLOCK_DIM_Z = 1,
          int LEGACY_PTX_ARCH = 0>
class BlockExchange {
    static constexpr int BLOCK_THREADS = BLOCK_DIM_X * BLOCK_DIM_Y * BLOCK_DIM_Z;
    static constexpr int TILE_ITEMS = BLOCK_THREADS * ITEMS_PER_THREAD;

public:
    // Uninitialized storage so it is trivially constructible in a __shared__ union.
    struct TempStorage {
        alignas(T) unsigned char storage[sizeof(T) * TILE_ITEMS];

        __host__ __device__ T* data() { return reinterpret_cast<T*>(storage); }
        __host__ __device__ const T* data() const { return reinterpret_cast<const T*>(storage); }
    };

    __host__ __device__ explicit BlockExchange(TempStorage& temp)
        : temp_(temp), linear_tid_(RowMajorTid()) {}
    __host__ __device__ BlockExchange(TempStorage& temp, int linear_tid)
        : temp_(temp), linear_tid_(linear_tid) {}

    // Striped to blocked arrangement.
    __host__ __device__ void StripedToBlocked(T (&items)[ITEMS_PER_THREAD],
                                              T (&output)[ITEMS_PER_THREAD]) {
        T* buf = temp_.data();
        for (int i = 0; i < ITEMS_PER_THREAD; ++i) {
            buf[linear_tid_ + i * BLOCK_THREADS] = items[i];
        }
#ifdef __CUDA_ARCH__
        __syncthreads();
#endif
        for (int i = 0; i < ITEMS_PER_THREAD; ++i) {
            output[i] = buf[linear_tid_ * ITEMS_PER_THREAD + i];
        }
#ifdef __CUDA_ARCH__
        __syncthreads();
#endif
    }

    // Blocked to striped arrangement.
    __host__ __device__ void BlockedToStriped(T (&items)[ITEMS_PER_THREAD],
                                              T (&output)[ITEMS_PER_THREAD]) {
        T* buf = temp_.data();
        for (int i = 0; i < ITEMS_PER_THREAD; ++i) {
            buf[linear_tid_ * ITEMS_PER_THREAD + i] = items[i];
        }
#ifdef __CUDA_ARCH__
        __syncthreads();
#endif
        for (int i = 0; i < ITEMS_PER_THREAD; ++i) {
            output[i] = buf[linear_tid_ + i * BLOCK_THREADS];
        }
#ifdef __CUDA_ARCH__
        __syncthreads();
#endif
    }

    // In-place variants.
    __host__ __device__ void StripedToBlocked(T (&items)[ITEMS_PER_THREAD]) {
        T tmp[ITEMS_PER_THREAD];
        StripedToBlocked(items, tmp);
        for (int i = 0; i < ITEMS_PER_THREAD; ++i) items[i] = tmp[i];
    }

    __host__ __device__ void BlockedToStriped(T (&items)[ITEMS_PER_THREAD]) {
        T tmp[ITEMS_PER_THREAD];
        BlockedToStriped(items, tmp);
        for (int i = 0; i < ITEMS_PER_THREAD; ++i) items[i] = tmp[i];
    }

private:
    static __host__ __device__ int RowMajorTid() {
#ifdef __CUDA_ARCH__
        return threadIdx.x + BLOCK_DIM_X * (threadIdx.y + BLOCK_DIM_Y * threadIdx.z);
#else
        return 0;
#endif
    }

    TempStorage& temp_;
    int linear_tid_;
};

}  // namespace cub
