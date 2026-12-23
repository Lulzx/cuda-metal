// A block-level tensor-core GEMM: eight warps, each accumulating a 2x4 group of
// 16x16 tiles over K, with A and B streamed through dynamic shared memory. The
// single-tile checks in wmma_numeric_probe.cu miss errors in the loops around
// mma_sync, which once updated only the first accumulator of each warp. Runs
// with shared memory below and above what Apple GPUs hold in threadgroup memory.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <mma.h>

#include <cstdio>
#include <vector>

namespace wmma = nvcuda::wmma;

constexpr int kTile = 16;
constexpr int kWarpRows = 2;   // accumulator tiles per warp
constexpr int kWarpCols = 4;
constexpr int kBlockTiles = 8;  // tiles per block side
constexpr int kSide = kBlockTiles * kTile;
constexpr int kDepth = 4 * kSide;
constexpr int kBlocks = 2;

template <int kChunk, int kSkew, typename T>
__global__ void block_gemm(const T* a, const T* b, float* out) {
    extern __shared__ char shared_bytes[];
    T(*rows)[kChunk * kTile + kSkew] =
        reinterpret_cast<T(*)[kChunk * kTile + kSkew]>(shared_bytes);
    const int warp = threadIdx.x / 32;
    const int warp_row = warp / 2 * kWarpRows;
    const int warp_col = warp % 2 * kWarpCols;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c[kWarpRows][kWarpCols];
    for (int i = 0; i < kWarpRows; i++)
        for (int j = 0; j < kWarpCols; j++) wmma::fill_fragment(c[i][j], 1.0f);

    for (int k = 0; k < kDepth / kTile; k += kChunk) {
        for (int i = threadIdx.x; i < kSide * kChunk * kTile; i += blockDim.x) {
            const int row = i / (kChunk * kTile), col = i % (kChunk * kTile);
            rows[row][col] = a[(blockIdx.x * kSide + row) * kDepth + k * kTile + col];
            rows[kSide + row][col] = b[row * kDepth + k * kTile + col];
        }
        __syncthreads();
        for (int step = 0; step < kChunk; step++) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, T, wmma::row_major> af[kWarpRows];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, T, wmma::col_major> bf[kWarpCols];
#pragma unroll
            for (int i = 0; i < kWarpRows; i++)
                wmma::load_matrix_sync(af[i], &rows[(warp_row + i) * kTile][step * kTile],
                                       kChunk * kTile + kSkew);
#pragma unroll
            for (int j = 0; j < kWarpCols; j++)
                wmma::load_matrix_sync(bf[j], &rows[kSide + (warp_col + j) * kTile][step * kTile],
                                       kChunk * kTile + kSkew);
#pragma unroll
            for (int i = 0; i < kWarpRows; i++)
#pragma unroll
                for (int j = 0; j < kWarpCols; j++) wmma::mma_sync(c[i][j], af[i], bf[j], c[i][j]);
        }
        __syncthreads();
    }
    for (int i = 0; i < kWarpRows; i++)
        for (int j = 0; j < kWarpCols; j++)
            wmma::store_matrix_sync(
                out + ((blockIdx.x * kBlockTiles + warp_row + i) * kSide + warp_col + j) * kTile,
                c[i][j], kSide, wmma::mem_row_major);
}

template <int kChunk, int kSkew, typename T>
int check(const char* name) {
    const int out_rows = kBlocks * kSide;
    std::vector<T> a(out_rows * kDepth), b(kSide * kDepth);
    unsigned int seed = 1;
    const auto next = [&seed] {
        seed = seed * 1664525u + 1013904223u;
        return static_cast<float>((seed >> 16) % 5) - 1.0f;
    };
    for (T& value : a) value = T(next());
    for (T& value : b) value = T(next());

    T *device_a, *device_b;
    float* device_out;
    cudaMalloc(&device_a, a.size() * sizeof(T));
    cudaMalloc(&device_b, b.size() * sizeof(T));
    cudaMalloc(&device_out, out_rows * kSide * sizeof(float));
    cudaMemcpy(device_a, a.data(), a.size() * sizeof(T), cudaMemcpyHostToDevice);
    cudaMemcpy(device_b, b.data(), b.size() * sizeof(T), cudaMemcpyHostToDevice);
    cudaMemset(device_out, 0, out_rows * kSide * sizeof(float));

    const std::size_t bytes = 2 * kSide * (kChunk * kTile + kSkew) * sizeof(T);
    cudaFuncSetAttribute(block_gemm<kChunk, kSkew, T>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    block_gemm<kChunk, kSkew, T><<<kBlocks, 256, bytes>>>(device_a, device_b, device_out);
    if (cudaGetLastError() != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) {
        std::printf("FAIL: %s: launch failed\n", name);
        return 1;
    }
    std::vector<float> out(out_rows * kSide);
    cudaMemcpy(out.data(), device_out, out.size() * sizeof(float), cudaMemcpyDeviceToHost);
    int wrong = 0;
    for (int i = 0; i < out_rows; i++) {
        for (int j = 0; j < kSide; j++) {
            float expected = 1.0f;  // small integers, so exact
            for (int k = 0; k < kDepth; k++)
                expected += static_cast<float>(a[i * kDepth + k]) *
                            static_cast<float>(b[j * kDepth + k]);
            if (out[i * kSide + j] != expected && wrong++ == 0)
                std::printf("FAIL: %s: [%d][%d] is %g, expected %g\n", name, i, j,
                            out[i * kSide + j], expected);
        }
    }
    if (wrong != 0) std::printf("FAIL: %s: %d of %zu wrong\n", name, wrong, out.size());
    cudaFree(device_a);
    cudaFree(device_b);
    cudaFree(device_out);
    return wrong != 0;
}

int main() {
    int failures = 0;
    failures += check<2, 0, __nv_bfloat16>("bf16, 16 KB shared");
    failures += check<8, 16, __nv_bfloat16>("bf16, 72 KB shared");
    failures += check<2, 0, half>("fp16, 16 KB shared");
    if (failures != 0) return 1;
    std::printf("PASS: block-level tensor-core GEMM\n");
    return 0;
}
