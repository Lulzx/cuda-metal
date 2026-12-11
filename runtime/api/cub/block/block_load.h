#pragma once
// CuMetal CUB shim: BlockLoad — cooperative block-wide data loading.

#include <cuda_runtime.h>
#include <cstring>

namespace cub {

enum BlockLoadAlgorithm {
    BLOCK_LOAD_DIRECT,
    BLOCK_LOAD_VECTORIZE,
    BLOCK_LOAD_TRANSPOSE,
    BLOCK_LOAD_WARP_TRANSPOSE,
    BLOCK_LOAD_STRIPED
};

template <typename InputT, int BLOCK_DIM_X, int ITEMS_PER_THREAD,
          BlockLoadAlgorithm ALGORITHM = BLOCK_LOAD_DIRECT,
          int BLOCK_DIM_Y = 1, int BLOCK_DIM_Z = 1, int LEGACY_PTX_ARCH = 0>
class BlockLoad {
    static constexpr int BLOCK_THREADS = BLOCK_DIM_X * BLOCK_DIM_Y * BLOCK_DIM_Z;
    static constexpr int TILE_ITEMS = BLOCK_THREADS * ITEMS_PER_THREAD;

public:
    // Trivially constructible so it can live in a __shared__ union.
    struct TempStorage {
        unsigned char dummy;
    };

    __host__ __device__ explicit BlockLoad(TempStorage&) : linear_tid_(RowMajorTid()) {}
    __host__ __device__ BlockLoad(TempStorage&, int linear_tid) : linear_tid_(linear_tid) {}

    // Load a full tile in blocked arrangement.
    template <typename InputIteratorT>
    __host__ __device__ void Load(InputIteratorT block_itr, InputT (&items)[ITEMS_PER_THREAD]) {
        for (int i = 0; i < ITEMS_PER_THREAD; ++i) {
            items[i] = static_cast<InputT>(block_itr[linear_tid_ * ITEMS_PER_THREAD + i]);
        }
    }

    // Load a partial tile without out-of-bounds default.
    template <typename InputIteratorT>
    __host__ __device__ void Load(InputIteratorT block_itr, InputT (&items)[ITEMS_PER_THREAD],
                                  int valid_items) {
        for (int i = 0; i < ITEMS_PER_THREAD; ++i) {
            const int idx = linear_tid_ * ITEMS_PER_THREAD + i;
            if (idx < valid_items) {
                items[i] = static_cast<InputT>(block_itr[idx]);
            }
        }
    }

    // Load a partial tile with a default value for out-of-bounds items.
    template <typename InputIteratorT, typename DefaultT>
    __host__ __device__ void Load(InputIteratorT block_itr, InputT (&items)[ITEMS_PER_THREAD],
                                  int valid_items, DefaultT oob_default) {
        const InputT def = static_cast<InputT>(oob_default);
        for (int i = 0; i < ITEMS_PER_THREAD; ++i) {
            const int idx = linear_tid_ * ITEMS_PER_THREAD + i;
            items[i] = (idx < valid_items) ? static_cast<InputT>(block_itr[idx]) : def;
        }
    }

    // Striped load.
    template <typename InputIteratorT>
    __host__ __device__ void LoadStriped(InputIteratorT block_itr,
                                         InputT (&items)[ITEMS_PER_THREAD]) {
        for (int i = 0; i < ITEMS_PER_THREAD; ++i) {
            items[i] = static_cast<InputT>(block_itr[linear_tid_ + i * BLOCK_THREADS]);
        }
    }

private:
    static __host__ __device__ int RowMajorTid() {
#ifdef __CUDA_ARCH__
        return threadIdx.x + BLOCK_DIM_X * (threadIdx.y + BLOCK_DIM_Y * threadIdx.z);
#else
        return 0;
#endif
    }

    int linear_tid_;
};

}  // namespace cub
