// Bit-count intrinsics on constants and on sign-extended narrow values.
//
// Metal's clz(1) is a 32-bit count, so a 64-bit count of a literal needs its
// operand typed. Apple's GPU compiler also counts a 16-bit value sign-extended
// to 32 bits as if it were zero-extended: popcount(int(short(-1))) is 16 there.
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>

constexpr int kCount = 256;

__host__ __device__ uint32_t leading64(uint64_t x) {
#ifdef __CUDA_ARCH__
    return __clzll(x);
#else
    return x ? __builtin_clzll(x) : 64;
#endif
}
__host__ __device__ uint32_t leading32(uint32_t x) {
#ifdef __CUDA_ARCH__
    return __clz(x);
#else
    return x ? __builtin_clz(x) : 32;
#endif
}
__host__ __device__ uint32_t bits64(uint64_t x) {
#ifdef __CUDA_ARCH__
    return __popcll(x);
#else
    return __builtin_popcountll(x);
#endif
}
__host__ __device__ uint32_t bits32(uint32_t x) {
#ifdef __CUDA_ARCH__
    return __popc(x);
#else
    return __builtin_popcount(x);
#endif
}
__host__ __device__ uint32_t first64(uint64_t x) {
#ifdef __CUDA_ARCH__
    return __ffsll(x);
#else
    return __builtin_ffsll(x);
#endif
}
__host__ __device__ uint32_t first32(uint32_t x) {
#ifdef __CUDA_ARCH__
    return __ffs(x);
#else
    return __builtin_ffs(x);
#endif
}

template <int Case>
__host__ __device__ uint32_t evaluate(uint64_t x) {
    const uint32_t y = uint32_t(x);
    switch (Case) {
        case 0: return leading64(x);
        case 1: return leading32(y);
        case 2: return bits64(x);
        case 3: return bits32(y);
        case 4: return first64(x);
        case 5: return first32(y);
        case 6: return leading64(1) * 100 + leading64(32);
        case 7: return bits64(~0ull) * 100 + bits64(uint64_t(-2));
        case 8: return leading32(0) * 100 + leading64(0) + first64(0x100000000ull);
        case 9: return leading32(uint32_t(int16_t(y)));
        case 10: return bits32(uint32_t(int16_t(y)));
        case 11: return leading32(uint32_t(int8_t(y))) * 100 + bits32(uint32_t(int8_t(y)));
        case 12: return leading64(uint64_t(int16_t(y))) * 100 + bits64(uint64_t(int16_t(y)));
        case 13: return bits32(uint32_t(int16_t(y)) ^ uint32_t(int16_t(y >> 9)));
        case 14: {
            const uint32_t first = first32(uint32_t(int16_t(int16_t(y) * int16_t(y >> 3))));
            return (y | 1) << (first & 15);
        }
        case 15: return first32(0) + first64(0);
        default: return first32(uint32_t(int16_t(y))) * 100 + first64(uint64_t(int16_t(y)));
    }
}

template <int Case>
__global__ void count_bits(const uint64_t* in, uint32_t* out) {
    out[threadIdx.x] = evaluate<Case>(in[threadIdx.x]);
}

template <int Case>
int check_all(const uint64_t* host, const uint64_t* in, uint32_t* out) {
    if constexpr (Case < 0) {
        return 0;
    } else {
        uint32_t got[kCount];
        count_bits<Case><<<1, kCount>>>(in, out);
        int failures = cudaMemcpy(got, out, sizeof got, cudaMemcpyDeviceToHost) != cudaSuccess;
        for (int i = 0; i < kCount && failures == 0; ++i) {
            if (got[i] != evaluate<Case>(host[i])) {
                std::printf("FAIL: case %d input %llx got %u want %u\n", Case,
                            (unsigned long long)host[i], got[i], evaluate<Case>(host[i]));
                failures = 1;
            }
        }
        return failures + check_all<Case - 1>(host, in, out);
    }
}

int main() {
    uint64_t host[kCount];
    for (int i = 0; i < kCount; ++i)
        host[i] = i < 64 ? 1ull << i : i < 130 ? uint64_t(i - 64) : (i * 0x9e3779b97f4a7c15ull) >> (i & 63);
    uint64_t* in = nullptr;
    uint32_t* out = nullptr;
    cudaMalloc(&in, sizeof host);
    cudaMalloc(&out, kCount * sizeof(uint32_t));
    cudaMemcpy(in, host, sizeof host, cudaMemcpyHostToDevice);
    if (check_all<16>(host, in, out) != 0) return 1;
    std::printf("PASS: bit counts on Apple GPU\n");
    return 0;
}
