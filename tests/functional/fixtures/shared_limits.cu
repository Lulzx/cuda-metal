// Launches with dynamic and static shared memory on both sides of Metal's 32 KB
// limit and of the 64 KB that Apple GPUs can really address. Every launch must
// compute the right answer or be refused; none may finish with wrong data.
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

extern __shared__ int dynamic_words[];
extern __shared__ float dynamic_floats[];

constexpr int kBlocks = 16;
constexpr int kThreads = 256;
constexpr int kStaticWords = 4096;

__global__ void dynamic_only(int words, int* wrong, int* ran) {
    const int thread = threadIdx.x;
    for (int i = thread; i < words; i += kThreads) dynamic_words[i] = i * 7 + blockIdx.x;
    __syncthreads();
    int bad = 0;
    for (int i = (thread + 1) % kThreads; i < words; i += kThreads)
        bad += dynamic_words[i] != i * 7 + static_cast<int>(blockIdx.x);
    atomicAdd(wrong, bad);
    atomicAdd(ran, 1);
}

__global__ void dynamic_and_static(int words, int* wrong, int* ran) {
    __shared__ int static_words[kStaticWords];
    const int thread = threadIdx.x;
    for (int i = thread; i < words; i += kThreads) dynamic_words[i] = i * 7 + blockIdx.x;
    for (int i = thread; i < kStaticWords; i += kThreads) static_words[i] = -i - 1;
    __syncthreads();
    int bad = 0;
    for (int i = (thread + 1) % kThreads; i < words; i += kThreads)
        bad += dynamic_words[i] != i * 7 + static_cast<int>(blockIdx.x);
    for (int i = (thread + 1) % kThreads; i < kStaticWords; i += kThreads)
        bad += static_words[i] != -i - 1;
    atomicAdd(wrong, bad);
    atomicAdd(ran, 1);
}

// CUDA starts every extern __shared__ array at the same address, and a static
// variable must not overlap them.
__global__ void two_dynamic_names(int* wrong, int* ran) {
    __shared__ int marker;
    const int thread = threadIdx.x;
    if (thread == 0) marker = 12345;
    dynamic_words[thread] = 0x3f800000 + thread;
    __syncthreads();
    const int next = (thread + 1) % kThreads;
    const int bits = __float_as_int(dynamic_floats[next]);
    atomicAdd(wrong, (bits != 0x3f800000 + next) + (marker != 12345));
    atomicAdd(ran, 1);
}

int main() {
    // The legacy PTX backend has no spill variant and may refuse a launch.
    const bool may_refuse = std::getenv("CUMETAL_LIMITS_MAY_REFUSE") != nullptr;
    int* device = nullptr;
    if (cudaMalloc(&device, 2 * sizeof(int)) != cudaSuccess) return 1;
    cudaFuncSetAttribute(dynamic_only, cudaFuncAttributeMaxDynamicSharedMemorySize, 99 * 1024);
    cudaFuncSetAttribute(dynamic_and_static, cudaFuncAttributeMaxDynamicSharedMemorySize,
                         83 * 1024);
    cudaGetLastError();

    int failures = 0;
    for (int with_static = 0; with_static < 2; ++with_static) {
        for (const int kilobytes : {8, 16, 32, 48, 49, 64, 65, 72, 80, 96}) {
            int host[2] = {0, 0};
            cudaMemcpy(device, host, sizeof(host), cudaMemcpyHostToDevice);
            const std::size_t bytes = static_cast<std::size_t>(kilobytes) * 1024;
            const int words = static_cast<int>(bytes / sizeof(int));
            if (with_static) {
                dynamic_and_static<<<kBlocks, kThreads, bytes>>>(words, device, device + 1);
            } else {
                dynamic_only<<<kBlocks, kThreads, bytes>>>(words, device, device + 1);
            }
            const cudaError_t launched = cudaGetLastError();
            cudaDeviceSynchronize();
            cudaGetLastError();
            cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost);

            const bool over_cuda_limit = with_static && kilobytes > 83;
            const bool refused = launched != cudaSuccess && host[1] == 0;
            const bool correct =
                launched == cudaSuccess && host[0] == 0 && host[1] == kBlocks * kThreads;
            const bool ok = over_cuda_limit ? refused : correct || (may_refuse && refused);
            if (!ok) {
                std::printf("FAIL: %d KB dynamic%s: launch=%d ran=%d wrong=%d\n", kilobytes,
                            with_static ? " + 16 KB static" : "", static_cast<int>(launched),
                            host[1], host[0]);
                ++failures;
            }
        }
    }
    int host[2] = {0, 0};
    cudaMemcpy(device, host, sizeof(host), cudaMemcpyHostToDevice);
    two_dynamic_names<<<kBlocks, kThreads, kThreads * sizeof(int)>>>(device, device + 1);
    const cudaError_t launched = cudaGetLastError();
    cudaDeviceSynchronize();
    cudaGetLastError();
    cudaMemcpy(host, device, sizeof(host), cudaMemcpyDeviceToHost);
    if (launched == cudaSuccess ? host[0] != 0 || host[1] != kBlocks * kThreads : !may_refuse) {
        std::printf("FAIL: two dynamic names: launch=%d ran=%d wrong=%d\n",
                    static_cast<int>(launched), host[1], host[0]);
        ++failures;
    }
    cudaFree(device);
    if (failures != 0) return 1;
    std::printf("PASS: shared memory sizes around the threadgroup limits\n");
    return 0;
}
