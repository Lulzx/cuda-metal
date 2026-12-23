// Texture objects passed as kernel arguments next to ordinary pointers and
// 64-bit scalars.
//
// Clang marks pointer parameters `.ptr` but leaves a cudaTextureObject_t as a
// plain .u64, indistinguishable by declaration from a hash or a stride. The
// launch must bind the handle's descriptor and still pass the scalar by value:
// binding the handle's own bytes made every fetch return zero without an error.
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>

constexpr int kWidth = 64, kHeight = 32;

__global__ void sample(float* out, cudaTextureObject_t texture, uint64_t salt, int normalized) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const float value = normalized
        ? tex2D<float>(texture, (x + 0.5f) / kWidth, (y + 0.5f) / kHeight)
        : tex2D<float>(texture, x + 0.5f, y + 0.5f);
    out[y * kWidth + x] = value + float(uint32_t(salt >> 32) - 0x12345678u);
}

int main() {
    static float host[kWidth * kHeight], got[kWidth * kHeight];
    for (int i = 0; i < kWidth * kHeight; ++i) host[i] = float(i + 1);
    float* out = nullptr;
    cudaMalloc(&out, sizeof got);
    const cudaChannelFormatDesc format = cudaCreateChannelDesc<float>();
    int failures = 0;
    for (int mode = 0; mode < 4; ++mode) {
        const int normalized = mode & 1, linear = mode >> 1;
        cudaArray_t array;
        cudaMallocArray(&array, &format, kWidth, kHeight);
        cudaMemcpy2DToArray(array, 0, 0, host, kWidth * sizeof(float), kWidth * sizeof(float),
                            kHeight, cudaMemcpyHostToDevice);
        cudaResourceDesc resource = {};
        resource.resType = cudaResourceTypeArray;
        resource.res.array.array = array;
        cudaTextureDesc description = {};
        description.addressMode[0] = description.addressMode[1] =
            normalized ? cudaAddressModeWrap : cudaAddressModeClamp;
        description.filterMode = linear ? cudaFilterModeLinear : cudaFilterModePoint;
        description.readMode = cudaReadModeElementType;
        description.normalizedCoords = normalized;
        cudaTextureObject_t texture = 0;
        cudaCreateTextureObject(&texture, &resource, &description, nullptr);
        sample<<<dim3(8, 4), dim3(8, 8)>>>(out, texture, 0x1234567800000001ull, normalized);
        cudaMemcpy(got, out, sizeof got, cudaMemcpyDeviceToHost);
        for (int i = 0; i < kWidth * kHeight; ++i) {
            if (std::fabs(got[i] - host[i]) > 0.01f) {
                std::printf("FAIL: normalized=%d linear=%d texel %d got %g want %g\n", normalized,
                            linear, i, got[i], host[i]);
                ++failures;
                break;
            }
        }
        cudaDestroyTextureObject(texture);
        cudaFreeArray(array);
    }
    if (failures != 0 || cudaGetLastError() != cudaSuccess) return 1;
    std::printf("PASS: texture object arguments on Apple GPU\n");
    return 0;
}
