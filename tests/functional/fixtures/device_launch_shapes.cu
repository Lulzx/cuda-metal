// The shapes a CUDA dynamic-parallelism kernel compiles to, taken from the
// cdpQuadtree and cdpAdvancedQuicksort samples: a device-side stream around the
// launch, printf on the error path beside other calls, `bfind`, and pointers to
// shared memory kept in a local array and reloaded with a runtime index. The
// table has a kernel of its own: beside other addresses held in local memory, a
// reload could name any of them, and CuMetal refuses that.
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>

constexpr int kThreads = 128;
constexpr int kWarps = kThreads / 32;

static __device__ __forceinline__ uint32_t find_msb(uint32_t x) {
    uint32_t bit;
    asm volatile("bfind.u32 %0, %1;" : "=r"(bit) : "r"(x));
    return bit;
}
static __device__ __forceinline__ uint32_t find_signed(int32_t x) {
    uint32_t bit;
    asm volatile("bfind.s32 %0, %1;" : "=r"(bit) : "r"(x));
    return bit;
}
static __device__ __forceinline__ uint32_t find_wide(uint64_t x) {
    uint32_t bit;
    asm volatile("bfind.u64 %0, %1;" : "=r"(bit) : "l"(x));
    return bit;
}
static __device__ __forceinline__ uint32_t find_shift(uint32_t x) {
    uint32_t bit;
    asm volatile("bfind.shiftamt.u32 %0, %1;" : "=r"(bit) : "r"(x));
    return bit;
}

// Runs once per queued launch, on whatever the parent wrote.
__global__ void child(uint32_t* values, uint32_t add) {
    values[threadIdx.x] += add + __popc(threadIdx.x);
}

// Each warp counts through its own shared cell, reached from a local table.
__global__ void count_cells(uint32_t* values) {
    extern __shared__ uint32_t cells[];
    volatile uint32_t* table[kWarps];
    for (int w = 0; w < kWarps; ++w) table[w] = cells + w * kWarps;
    const uint32_t warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (warp == 0 && lane < kWarps)
        for (int w = 0; w < kWarps; ++w) cells[w * kWarps + lane] = 100u * w + lane;
    __syncthreads();
    // Every other thread reads what its warp's first four lanes then publish.
    const uint32_t seen = table[warp][lane % kWarps];
    __syncthreads();
    if (lane < kWarps) table[warp][lane] = seen + 1000u;
    __syncthreads();
    values[threadIdx.x] = cells[((warp + 1) % kWarps) * kWarps + lane % kWarps];
}

__global__ void parent(uint32_t* values, uint32_t* found, const uint32_t* in) {
    const uint32_t x = in[threadIdx.x];
    found[threadIdx.x * 4 + 0] = find_msb(x);
    found[threadIdx.x * 4 + 1] = find_signed(int32_t(x));
    found[threadIdx.x * 4 + 2] = find_wide(uint64_t(x) << 20);
    found[threadIdx.x * 4 + 3] = find_shift(x);
    __syncthreads();

    if (threadIdx.x == 0) {
        cudaStream_t stream;
        if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess)
            printf("no stream for %d values\n", __popc(x));
        child<<<1, kThreads, 0, stream>>>(values, 7u);
        if (cudaPeekAtLastError() != cudaSuccess)
            printf("launch failed: %s\n", cudaGetErrorString(cudaGetLastError()));
        child<<<1, kThreads, 0, stream>>>(values, 5u);
        cudaStreamDestroy(stream);
    }
}

static uint32_t msb(uint64_t x) {
    for (int bit = 63; bit >= 0; --bit)
        if (x >> bit & 1) return uint32_t(bit);
    return 0xffffffffu;
}

int main() {
    static uint32_t host[kThreads], values[kThreads], found[kThreads * 4];
    uint32_t x = 2463534242u;
    for (int i = 0; i < kThreads; ++i) {
        x ^= x << 13; x ^= x >> 17; x ^= x << 5;
        host[i] = x >> (i % 32);
    }
    host[1] = 0u; host[2] = 0xffffffffu; host[3] = 0x80000000u; host[4] = 1u;
    uint32_t *in, *device_values, *device_found;
    cudaMalloc(&in, sizeof host);
    cudaMalloc(&device_values, sizeof values);
    cudaMalloc(&device_found, sizeof found);
    cudaMemcpy(in, host, sizeof host, cudaMemcpyHostToDevice);
    count_cells<<<1, kThreads, kWarps * kWarps * sizeof(uint32_t)>>>(device_values);
    parent<<<1, kThreads>>>(device_values, device_found, in);
    if (cudaDeviceSynchronize() != cudaSuccess ||
        cudaMemcpy(values, device_values, sizeof values, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(found, device_found, sizeof found, cudaMemcpyDeviceToHost) != cudaSuccess) {
        std::printf("FAIL: %s\n", cudaGetErrorString(cudaGetLastError()));
        return 1;
    }
    for (int i = 0; i < kThreads; ++i) {
        const uint32_t cell = 100u * ((i / 32 + 1) % kWarps) + i % 32 % kWarps + 1000u;
        const uint32_t want = cell + 12u + 2u * uint32_t(__builtin_popcount(i));
        const uint32_t v = host[i];
        const uint32_t bits[4] = {msb(v), msb(int32_t(v) < 0 ? ~v : v), msb(uint64_t(v) << 20),
                                  v == 0 ? 0xffffffffu : 31u - msb(v)};
        if (values[i] != want) {
            std::printf("FAIL: value %d got %u want %u\n", i, values[i], want);
            return 1;
        }
        for (int k = 0; k < 4; ++k)
            if (found[i * 4 + k] != bits[k]) {
                std::printf("FAIL: bfind form %d of %08x got %u want %u\n", k, v, found[i * 4 + k], bits[k]);
                return 1;
            }
    }
    std::printf("PASS: device launch shapes on Apple GPU\n");
    return 0;
}
