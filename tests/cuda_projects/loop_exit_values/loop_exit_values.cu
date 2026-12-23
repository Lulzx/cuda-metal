// A loop result and the value the loop started from must stay distinct when the
// code after the loop is reached along several paths. The direct .cu path emits
// that code more than once, and used to store the loop result into the variable
// of the starting value.
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>

constexpr int kCount = 256;

__host__ __device__ __attribute__((noinline)) uint64_t mix(uint64_t h, uint64_t v) {
    return (h ^ (v + 0x9e3779b97f4a7c15ull)) * 0xff51afd7ed558ccdull;
}

__host__ __device__ uint64_t evaluate(const uint32_t* in) {
    const uint64_t start = uint64_t(in[0]) * 3 + in[1];
    uint64_t result = start;
    uint32_t extra = 1;
    switch (in[2] & 3u) {
        case 0:
            for (uint32_t i = 0; i < (in[3] & 7u); ++i) result = (result * 5) ^ in[i & 3u];
            break;
        case 1:
            if (in[3] & 16u) return mix(1, start);
        case 2:
            extra |= uint32_t(mix(in[0], extra));
        default:
            break;
    }
    return mix(mix(mix(1, result), start), extra);
}

__global__ void evaluate_all(const uint32_t* in, uint64_t* out) {
    uint32_t local[4];
    for (int i = 0; i < 4; ++i) local[i] = in[threadIdx.x * 4 + i];
    out[threadIdx.x] = evaluate(local);
}

int main() {
    static uint32_t host[kCount * 4];
    uint32_t state = 0x1234567;
    for (uint32_t& word : host) {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        word = state;
    }
    uint32_t* in = nullptr;
    uint64_t *out = nullptr, got[kCount];
    cudaMalloc(&in, sizeof host);
    cudaMalloc(&out, sizeof got);
    cudaMemcpy(in, host, sizeof host, cudaMemcpyHostToDevice);
    evaluate_all<<<1, kCount>>>(in, out);
    if (cudaMemcpy(got, out, sizeof got, cudaMemcpyDeviceToHost) != cudaSuccess) return 1;
    for (int i = 0; i < kCount; ++i) {
        const uint64_t want = evaluate(host + i * 4);
        if (got[i] != want) {
            std::printf("FAIL: thread %d path %u got %llx want %llx\n", i, host[i * 4 + 2] & 3u,
                        (unsigned long long)got[i], (unsigned long long)want);
            return 1;
        }
    }
    std::printf("PASS: loop exit values on Apple GPU\n");
    return 0;
}
