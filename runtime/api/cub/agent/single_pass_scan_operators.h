#pragma once
// CuMetal CUB shim: ScanTileState and TilePrefixCallbackOp for single-pass
// decoupled look-back prefix scans.

#include <cuda_runtime.h>
#include <cstddef>

namespace cub {

template <typename T, bool SINGLE_WORD = false>
struct ScanTileState {
    enum StatusWord : unsigned int {
        SCAN_TILE_OOB = 0u,
        SCAN_TILE_INVALID = 1u,
        SCAN_TILE_PARTIAL = 2u,
        SCAN_TILE_INCLUSIVE = 3u
    };

    unsigned int* d_status;
    T* d_partial;
    T* d_inclusive;

    __host__ __device__ __forceinline__ ScanTileState()
        : d_status(nullptr), d_partial(nullptr), d_inclusive(nullptr) {}

    static __host__ __device__ __forceinline__ size_t AlignUp(size_t n, size_t align) {
        return (n + align - 1) & ~(align - 1);
    }

    static __host__ __device__ __forceinline__ cudaError_t AllocationSize(
        int num_tiles, size_t& temp_storage_bytes) {
        if (num_tiles < 0) {
            temp_storage_bytes = 0;
            return cudaErrorInvalidValue;
        }
        const size_t n = static_cast<size_t>(num_tiles);
        const size_t value_align = (alignof(T) > 16) ? alignof(T) : 16;
        const size_t status_bytes = AlignUp(n * sizeof(unsigned int), value_align);
        const size_t value_bytes = AlignUp(n * sizeof(T), value_align);
        temp_storage_bytes = status_bytes + 2 * value_bytes;
        return cudaSuccess;
    }

    __host__ __device__ __forceinline__ cudaError_t Init(
        int num_tiles, void* d_temp_storage, size_t temp_storage_bytes) {
        size_t required = 0;
        cudaError_t err = AllocationSize(num_tiles, required);
        if (err != cudaSuccess) return err;
        if (temp_storage_bytes < required) return cudaErrorInvalidValue;
        if (num_tiles > 0 && d_temp_storage == nullptr) return cudaErrorInvalidValue;

        const size_t n = static_cast<size_t>(num_tiles);
        const size_t value_align = (alignof(T) > 16) ? alignof(T) : 16;
        const size_t status_bytes = AlignUp(n * sizeof(unsigned int), value_align);
        const size_t value_bytes = AlignUp(n * sizeof(T), value_align);

        char* base = static_cast<char*>(d_temp_storage);
        d_status = reinterpret_cast<unsigned int*>(base);
        d_partial = reinterpret_cast<T*>(base + status_bytes);
        d_inclusive = reinterpret_cast<T*>(base + status_bytes + value_bytes);
        return cudaSuccess;
    }

    __device__ __forceinline__ void InitializeStatus(int num_tiles) {
#ifdef __CUDA_ARCH__
        const int tile_idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        if (tile_idx < num_tiles) {
            d_status[tile_idx] = static_cast<unsigned int>(SCAN_TILE_INVALID);
        }
#else
        for (int i = 0; i < num_tiles; ++i) {
            d_status[i] = static_cast<unsigned int>(SCAN_TILE_INVALID);
        }
#endif
    }

    // Separate partial and inclusive arrays prevent a reader observing
    // SCAN_TILE_PARTIAL from seeing a torn or overwritten inclusive value.
    __device__ __forceinline__ void SetPartial(int tile_idx, T value) {
        d_partial[tile_idx] = value;
#ifdef __CUDA_ARCH__
        __threadfence();
        atomicExch(&d_status[tile_idx], static_cast<unsigned int>(SCAN_TILE_PARTIAL));
#else
        d_status[tile_idx] = static_cast<unsigned int>(SCAN_TILE_PARTIAL);
#endif
    }

    __device__ __forceinline__ void SetInclusive(int tile_idx, T value) {
        d_inclusive[tile_idx] = value;
#ifdef __CUDA_ARCH__
        __threadfence();
        atomicExch(&d_status[tile_idx], static_cast<unsigned int>(SCAN_TILE_INCLUSIVE));
#else
        d_status[tile_idx] = static_cast<unsigned int>(SCAN_TILE_INCLUSIVE);
#endif
    }

    __device__ __forceinline__ void WaitForValid(int tile_idx, unsigned int& status, T& value) {
#ifdef __CUDA_ARCH__
        unsigned int s = atomicAdd(&d_status[tile_idx], 0u);
        while (s == static_cast<unsigned int>(SCAN_TILE_INVALID)) {
            __threadfence();
            s = atomicAdd(&d_status[tile_idx], 0u);
        }
        __threadfence();
#else
        unsigned int s = d_status[tile_idx];
#endif
        value = (s == static_cast<unsigned int>(SCAN_TILE_INCLUSIVE))
                    ? d_inclusive[tile_idx]
                    : d_partial[tile_idx];
        status = s;
    }
};

template <typename T, typename ScanOpT, typename ScanTileStateT, int LEGACY_PTX_ARCH = 0>
struct TilePrefixCallbackOp {
    // Trivially constructible storage so it can live in a __shared__ union.
    struct TempStorage {
        alignas(T) unsigned char storage[sizeof(T)];
    };

    ScanTileStateT& tile_status;
    TempStorage& temp_storage;
    ScanOpT scan_op;
    int tile_idx;
    T exclusive_prefix;
    T inclusive_prefix;

    __device__ __forceinline__ TilePrefixCallbackOp(ScanTileStateT& tile_status,
                                                    TempStorage& temp_storage,
                                                    ScanOpT scan_op,
                                                    int tile_idx)
        : tile_status(tile_status),
          temp_storage(temp_storage),
          scan_op(scan_op),
          tile_idx(tile_idx),
          exclusive_prefix{},
          inclusive_prefix{} {}

    __device__ __forceinline__ TilePrefixCallbackOp(ScanTileStateT& tile_status,
                                                    TempStorage& temp_storage,
                                                    ScanOpT scan_op)
        : TilePrefixCallbackOp(tile_status, temp_storage, scan_op,
#ifdef __CUDA_ARCH__
                               static_cast<int>(blockIdx.x)
#else
                               0
#endif
          ) {}

    __device__ __forceinline__ T operator()(T block_aggregate) {
#ifdef __CUDA_ARCH__
        if (threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0) {
#endif
            if (tile_idx == 0) {
                tile_status.SetInclusive(0, block_aggregate);
                exclusive_prefix = T{};
                inclusive_prefix = block_aggregate;
            } else {
                tile_status.SetPartial(tile_idx, block_aggregate);

                int pred = tile_idx - 1;
                unsigned int status = 0u;
                T value{};
                tile_status.WaitForValid(pred, status, value);
                T running_prefix = value;

                while (status == static_cast<unsigned int>(ScanTileStateT::SCAN_TILE_PARTIAL) &&
                       pred > 0) {
                    --pred;
                    tile_status.WaitForValid(pred, status, value);
                    running_prefix = scan_op(value, running_prefix);
                }

                exclusive_prefix = running_prefix;
                inclusive_prefix = scan_op(exclusive_prefix, block_aggregate);
                tile_status.SetInclusive(tile_idx, inclusive_prefix);
            }
#ifdef __CUDA_ARCH__
        }
#endif
        return exclusive_prefix;
    }

    __device__ __forceinline__ int GetTileIdx() const { return tile_idx; }
    __device__ __forceinline__ T GetExclusivePrefix() const { return exclusive_prefix; }
    __device__ __forceinline__ T GetInclusivePrefix() const { return inclusive_prefix; }
};

}  // namespace cub
