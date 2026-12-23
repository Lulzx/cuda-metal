// Layout and vectorization of __shared__ tiles. The typed backend merges four
// adjacent 4-byte accesses into one float4 and pads rows of a tile so that
// lanes striding down a column land in different banks; both must keep every
// element at its own address. Each kernel is checked bit for bit on the host.
#include <cuda_runtime.h>
#include <mma.h>

#include <cstdio>

#define FILL_ROWS                                                         \
    for (int c = 0; c < 4; ++c) t[threadIdx.x][c] = in[threadIdx.x * 4 + c]; \
    __syncthreads();

// Lanes 0,1 come from row i and lanes 2,3 from row j: not one vector.
__global__ void mixed_rows(const float* in, float* out) {
    __shared__ float t[32][4];
    FILL_ROWS
    const int i = threadIdx.x, j = 31 - i;
    const float a = t[i][0], b = t[i][1], c = t[j][2], d = t[j][3];
    out[i * 4] = a; out[i * 4 + 1] = b; out[i * 4 + 2] = c; out[i * 4 + 3] = d;
}
static float mixed_rows_ref(const float* in, int i, int c) {
    return in[(c < 2 ? i : 31 - i) * 4 + c];
}

// The higher lanes are consumed before lane 0 is loaded.
__global__ void reverse_lanes(const float* in, float* out) {
    __shared__ float t[32][4];
    FILL_ROWS
    const int i = threadIdx.x;
    const float d = t[i][3]; out[i * 4 + 3] = d;
    const float c = t[i][2]; out[i * 4 + 2] = c;
    const float b = t[i][1]; out[i * 4 + 1] = b;
    const float a = t[i][0]; out[i * 4] = a;
}
static float reverse_lanes_ref(const float* in, int i, int c) { return in[i * 4 + c]; }

// Lanes 2,3 are at row i + i: the index contributes to the address twice.
__global__ void doubled_index(const float* in, float* out) {
    __shared__ float t[32][4];
    FILL_ROWS
    const int i = threadIdx.x & 15, o = threadIdx.x;
    const float(*p)[4] = &t[i];
    const float a = t[i][0], b = t[i][1], c = p[i][2], d = p[i][3];
    out[o * 4] = a; out[o * 4 + 1] = b; out[o * 4 + 2] = c; out[o * 4 + 3] = d;
}
static float doubled_index_ref(const float* in, int o, int c) {
    const int i = o & 15;
    return in[(c < 2 ? i : 2 * i) * 4 + c];
}

// The rows differ only by a narrowing conversion of the same index.
__global__ void narrowed_index(const float* in, float* out, int bias) {
    __shared__ float t[32][4];
    FILL_ROWS
    const int i = threadIdx.x, wide = (i & 15) + bias;  // bias = 0 on the host
    const int narrow = static_cast<unsigned char>(wide + 256 * 3 + 16) & 31;
    const float a = t[wide][0], b = t[wide][1], c = t[narrow][2], d = t[narrow][3];
    out[i * 4] = a; out[i * 4 + 1] = b; out[i * 4 + 2] = c; out[i * 4 + 3] = d;
}
static float narrowed_index_ref(const float* in, int o, int c) {
    const int i = o & 15;
    return in[(c < 2 ? i : i + 16) * 4 + c];
}

__global__ void store_rows(const float* in, float* out) {
    __shared__ float t[32][4];
    const int i = threadIdx.x, j = (i + 5) & 31;
    t[i][0] = in[i]; t[i][1] = in[i + 32]; t[j][2] = in[i + 64]; t[j][3] = in[i + 96];
    __syncthreads();
    for (int c = 0; c < 4; ++c) out[i * 4 + c] = t[i][c];
}
static float store_rows_ref(const float* in, int i, int c) {
    return in[(c < 2 ? i : (i + 27) & 31) + c * 32];
}

// Rows of five floats: only every fourth row starts on 16 bytes.
__global__ void unaligned_rows(const float* in, float* out) {
    __shared__ float t[32][5];
    const int i = threadIdx.x, q = 31 - i;
    t[i][0] = in[i]; t[i][1] = in[i + 32]; t[i][2] = in[i + 64]; t[i][3] = in[i + 96];
    __syncthreads();
    const float a = t[q][0], b = t[q][1], c = t[q][2], d = t[q][3];
    out[i * 4] = a; out[i * 4 + 1] = b; out[i * 4 + 2] = c; out[i * 4 + 3] = d;
}
static float unaligned_rows_ref(const float* in, int i, int c) { return in[(31 - i) + c * 32]; }

// Several planes in one array: padding the rows must not overlap the planes.
__global__ void planes(const float* in, float* out) {
    __shared__ float t[2][16][16];
    const int r = threadIdx.y, c = threadIdx.x;
    for (int p = 0; p < 2; ++p) t[p][r][c] = in[p * 256 + r * 16 + c];
    __syncthreads();
    for (int p = 0; p < 2; ++p) out[p * 256 + r * 16 + c] = t[p][c][r];
}
static float planes_ref(const float* in, int i) {
    return in[(i & 256) + (i & 15) * 16 + ((i >> 4) & 15)];
}

__global__ void transpose_tile(const float* in, float* out) {
    __shared__ float t[32][16];
    const int r = threadIdx.y, c = threadIdx.x;
    t[r][c] = in[r * 16 + c];
    __syncthreads();
    out[r * 16 + c] = t[c + (r & 16)][r & 15];
}
static float transpose_tile_ref(const float* in, int i) {
    const int r = i >> 4, c = i & 15;
    return in[(c + (r & 16)) * 16 + (r & 15)];
}

// One tile per warp, staged element by element and then read as a whole by a
// tensor-core operation, which sees the declared layout.
__global__ void warp_tiles(const float* in, float* out) {
    __shared__ float a[2][64], b[2][64], c[2][64];
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int h = 0; h < 2; ++h) {
        const int e = h * 32 + lane;
        a[w][e] = in[e]; b[w][e] = in[e + 64]; c[w][e] = 0.0f;
    }
    __syncthreads();
    nvcuda::wmma::__cumetal_wmma_f32_mma_8x8(&c[w][0], &a[w][0], &b[w][0]);
    __syncthreads();
    for (int h = 0; h < 2; ++h) out[w * 64 + h * 32 + lane] = c[w][h * 32 + lane];
}
static float warp_tiles_ref(const float* in, int i) {
    float sum = 0.0f;
    for (int k = 0; k < 8; ++k) sum += in[((i >> 3) & 7) * 8 + k] * in[64 + k * 8 + (i & 7)];
    return sum;
}

static float *in, *out, host_in[512], host_out[512];
static int failures = 0;

template <typename Reference>
static void check(const char* name, int count, Reference reference) {
    cudaMemcpy(host_out, out, sizeof host_out, cudaMemcpyDeviceToHost);
    int bad = 0;
    for (int i = 0; i < count; ++i) {
        const float want = reference(i);
        if (host_out[i] != want && !bad++)
            printf("FAIL: %s[%d] got %g want %g\n", name, i, host_out[i], want);
    }
    const cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) printf("FAIL: %s: %s\n", name, cudaGetErrorString(error));
    failures += bad != 0 || error != cudaSuccess;
    cudaMemset(out, 0, sizeof host_out);
}

#define CHECK_ROWS(kernel, ...)                                             \
    kernel<<<1, 32>>>(in, out __VA_ARGS__);                                 \
    check(#kernel, 128, [](int i) { return kernel##_ref(host_in, i / 4, i % 4); })

int main() {
    for (int i = 0; i < 512; ++i) host_in[i] = static_cast<float>(i + 1);
    cudaMalloc(&in, sizeof host_in);
    cudaMalloc(&out, sizeof host_out);
    cudaMemcpy(in, host_in, sizeof host_in, cudaMemcpyHostToDevice);
    cudaMemset(out, 0, sizeof host_out);

    CHECK_ROWS(mixed_rows);
    CHECK_ROWS(reverse_lanes);
    CHECK_ROWS(doubled_index);
    const int bias = 0;
    CHECK_ROWS(narrowed_index, , bias);
    CHECK_ROWS(store_rows);
    CHECK_ROWS(unaligned_rows);
    planes<<<1, dim3(16, 16)>>>(in, out);
    check("planes", 512, [](int i) { return planes_ref(host_in, i); });
    transpose_tile<<<1, dim3(16, 32)>>>(in, out);
    check("transpose_tile", 512, [](int i) { return transpose_tile_ref(host_in, i); });
    warp_tiles<<<1, 64>>>(in, out);
    check("warp_tiles", 128, [](int i) { return warp_tiles_ref(host_in, i); });

    cudaFree(in);
    cudaFree(out);
    if (failures != 0) return 1;
    printf("PASS: shared tile layout on Apple GPU\n");
    return 0;
}
