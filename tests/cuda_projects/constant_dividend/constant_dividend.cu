// Integer division whose dividend is a compile-time constant, and comparisons
// and shifts whose constants print as signed literals.
//
// Apple's GPU compiler evaluates a 32-bit division through float. When it folds
// the dividend to a constant it trusts the rounded value and the quotient is
// wrong: 0xffffffffu / 3u came back as 0xd555557e and, with both sides folded
// late, 0xef6cbfc5u / 3u as 0x4fceeac4. A signed division, and a 64-bit one it
// can narrow to 32 bits, fail the same way.
// Every quotient and remainder here is checked against the host.
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>

constexpr int kCount = 1024;

template <typename T>
__host__ __device__ __attribute__((noinline)) T quotient(T a, T b) { return a / b; }

template <typename T>
__host__ __device__ __attribute__((noinline)) T remainder_of(T a, T b) { return a % b; }

// A constant that only Metal's compiler folds: Clang keeps the call.
__host__ __device__ __attribute__((noinline)) uint32_t reversed(uint32_t x) {
#ifdef __CUDA_ARCH__
    return __brev(x);
#else
    uint32_t r = 0;
    for (int i = 0; i < 32; ++i) r |= (x >> i & 1u) << (31 - i);
    return r;
#endif
}

template <int Case>
__host__ __device__ uint64_t evaluate(uint32_t y) {
    const uint32_t odd = y | 1u;
    switch (Case) {
        case 0: return 0xffffffffu / odd;
        case 1: return 0xffffffffu % odd;
        case 2: return 0xffffff80u / odd;
        case 3: return 0xffffff7fu / odd;                      // just below the affected range
        case 4: return 0x80000000u % odd;
        case 5: return 0xffffffffull / uint64_t(odd);          // narrowed to 32 bits
        case 6: return 0xffffff90ull % uint64_t(odd);
        case 7: return uint64_t(int64_t(0xffffffffll) / int64_t(uint64_t(odd)));
        case 8: return uint64_t(int64_t(-0xffffffffll) % int64_t(uint64_t(odd)));
        case 9: return quotient<uint32_t>(0xffffffffu, odd);   // constant only after inlining
        case 10: return ((odd > 100u) ? 0xffffffffu : 0xfffffff0u) / odd;
        case 11: return 0xffffffffffffffffull / (uint64_t(odd) << 9 | 1u);
        case 12: return uint64_t(int64_t(-9223372036854775807ll - 1) / int64_t(uint64_t(odd) + 1));
        case 13: {
            uint32_t x = 0xffffffffu;                          // constant on the first trip only
            for (int i = 0; i < 3; ++i) x = x / odd + 0xfffffff0u;
            return x;
        }
        case 14: return uint64_t(int64_t(-7) / int64_t(-int64_t(odd)));
        case 15: return uint64_t(uint32_t(int32_t(-2147483647 - 1) / int32_t(odd >> 1 | 1u)));
        // 0x80000000u and 2^63 have no signed spelling of their own type.
        case 16: return (y > 0x80000000u) | (y >= 0x80000000u) << 1 | (0x80000000u < y) << 2;
        case 17: return (uint64_t(y) << 32 > 0x8000000000000000ull) | uint64_t(int32_t(y) > -2147483647 - 1) << 1;
        case 18: return uint16_t(y) == uint16_t(0xfffb) ? 1u : uint16_t(y) / uint16_t(0xfffb);
        // A shift has the type of its left side, whatever the count is.
        case 19: return (0xffffffffu >> (y & 31u)) ^ uint32_t(int32_t(-77) >> (y & 31u));
        // Both sides constant, but only once Metal has inlined the calls.
        case 20: return quotient<uint32_t>(reversed(0xa3fd36f7u), reversed(0xc0000000u));   // 0xef6cbfc5 / 3
        case 21: return remainder_of<uint32_t>(reversed(0xa3fd36f7u), reversed(0xc0000000u));
        case 22: return uint64_t(int64_t(quotient<int32_t>(int32_t(reversed(0x1434d995u)),  // 0xa99b2c28 / 9
                                                           int32_t(reversed(0x90000000u)))));
        case 23: return uint64_t(int64_t(remainder_of<int32_t>(int32_t(reversed(0x1434d995u)),
                                                               int32_t(reversed(0x90000000u)))));
        case 24: return quotient<uint64_t>(reversed(0xfeffffffu), reversed(0xe0000000u));   // 0xffffff7f / 7
        case 25: return uint64_t(remainder_of<int64_t>(
            int64_t(quotient<uint64_t>(0x8000000000000000ull, 0x7fffffffull)), int64_t(reversed(0x80000000u))));
        case 26: return uint64_t(quotient<int64_t>(-int64_t(reversed(0xfeffffffu)), int64_t(reversed(0xe0000000u))));
        default: return 0x8000000000000000ull % uint64_t(odd);
    }
}

template <int Case>
__global__ void divide(const uint32_t* in, uint64_t* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    out[i] = evaluate<Case>(in[i]);
}

template <int Case>
int check(const uint32_t* host, const uint32_t* in, uint64_t* out) {
    static uint64_t got[kCount];
    divide<Case><<<kCount / 64, 64>>>(in, out);
    if (cudaMemcpy(got, out, sizeof got, cudaMemcpyDeviceToHost) != cudaSuccess) {
        std::printf("FAIL: case %d did not launch\n", Case);
        return 1;
    }
    for (int i = 0; i < kCount; ++i) {
        const uint64_t want = evaluate<Case>(host[i]);
        if (got[i] != want) {
            std::printf("FAIL: case %d divisor %u got %llx want %llx\n", Case, host[i] | 1u,
                        (unsigned long long)got[i], (unsigned long long)want);
            return 1;
        }
    }
    return 0;
}

template <int Case>
int check_all(const uint32_t* host, const uint32_t* in, uint64_t* out) {
    if constexpr (Case < 0) return 0;
    else return check<Case>(host, in, out) + check_all<Case - 1>(host, in, out);
}

int main() {
    static uint32_t host[kCount];
    uint32_t x = 2463534242u;
    for (int i = 0; i < kCount; ++i) {
        x ^= x << 13; x ^= x >> 17; x ^= x << 5;
        host[i] = i < 64 ? uint32_t(i) : x >> (x & 31u);
    }
    host[64] = 0xffffffffu;
    host[65] = 0x80000000u;
    host[66] = 0x80000001u;
    host[67] = 0xfffbu;
    uint32_t* in = nullptr;
    uint64_t* out = nullptr;
    cudaMalloc(&in, sizeof host);
    cudaMalloc(&out, kCount * sizeof(uint64_t));
    cudaMemcpy(in, host, sizeof host, cudaMemcpyHostToDevice);
    const int failures = check_all<27>(host, in, out);
    if (failures != 0) return 1;
    std::printf("PASS: constant dividends on Apple GPU\n");
    return 0;
}
