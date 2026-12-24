// Integer data must survive host-to-device copies unchanged. The runtime
// rewrites words that hold pointers, and pairs of small integers can look like
// addresses inside a multi-gigabyte allocation's CPU mapping. Allocations are
// therefore also mapped on the CPU at their GPU address, which is the pointer
// the program receives, and nothing in the original mapping is a pointer.
#include "cuda_runtime.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include <unistd.h>

int main() {
    // 8 GiB always covers a whole 4 GiB-aligned block of addresses, so some
    // upper half below makes {123, upper} an address inside the mapping.
    void* arena = nullptr;
    if (cudaMalloc(&arena, std::size_t{8} << 30) != cudaSuccess) {
        std::printf("SKIP: no 8 GiB allocation\n");
        return 77;
    }
    constexpr std::uint32_t kUppers = 0x10000;
    std::vector<std::uint32_t> data;
    for (std::uint32_t upper = 0; upper < kUppers; ++upper) {
        data.push_back(123);
        data.push_back(upper);
    }
    const std::size_t bytes = data.size() * sizeof(data[0]);
    void* device = nullptr;
    void* pinned = nullptr;
    if (cudaMalloc(&device, bytes) != cudaSuccess ||
        cudaMallocHost(&pinned, bytes) != cudaSuccess) {
        std::fprintf(stderr, "FAIL: allocation\n");
        return 1;
    }

    int failures = 0;
    for (const bool async : {false, true}) {
        std::vector<std::uint32_t> back(data.size());
        const cudaError_t copied =
            async ? cudaMemcpyAsync(device, data.data(), bytes, cudaMemcpyHostToDevice, nullptr)
                  : cudaMemcpy(device, data.data(), bytes, cudaMemcpyHostToDevice);
        if (copied != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess ||
            cudaMemcpy(back.data(), device, bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
            std::fprintf(stderr, "FAIL: copy\n");
            return 1;
        }
        std::size_t changed = 0;
        for (std::size_t i = 0; i < data.size(); ++i) changed += back[i] != data[i];
        if (changed != 0) {
            std::fprintf(stderr, "FAIL: %s copy changed %zu integers\n",
                         async ? "async" : "sync", changed);
            ++failures;
        }
    }

    // Registered memory has distinct host and device pointers. Both must be
    // copied unchanged, since data may equal either.
    const std::size_t page = static_cast<std::size_t>(getpagesize());
    void* registered = nullptr;
    void* registered_device = nullptr;
    cudaPointerAttributes attributes{};
    if (posix_memalign(&registered, page, page) != 0 ||
        cudaHostRegister(registered, page, cudaHostRegisterMapped) != cudaSuccess ||
        cudaHostGetDevicePointer(&registered_device, registered, 0) != cudaSuccess ||
        cudaPointerGetAttributes(&attributes, registered) != cudaSuccess) {
        std::fprintf(stderr, "FAIL: register\n");
        return 1;
    }
    if (registered_device == registered || attributes.devicePointer != registered_device ||
        attributes.hostPointer != registered) {
        std::fprintf(stderr, "FAIL: registered memory needs a separate device pointer\n");
        ++failures;
    }
    for (void* pointer : {pinned, registered, registered_device}) {
        const std::uintptr_t sent = reinterpret_cast<std::uintptr_t>(pointer) + 8;
        std::uintptr_t restored = 0;
        std::uint32_t halves[2] = {};
        cudaMemcpy(device, &sent, sizeof(sent), cudaMemcpyHostToDevice);
        cudaMemcpy(&restored, device, sizeof(restored), cudaMemcpyDeviceToHost);
        // A 4-byte copy cannot be rewritten, so it shows what is really stored.
        for (int i = 0; i < 2; ++i) {
            cudaMemcpy(&halves[i], static_cast<char*>(device) + 4 * i, 4, cudaMemcpyDeviceToHost);
        }
        const std::uintptr_t stored = (std::uintptr_t{halves[1]} << 32) | halves[0];
        if (stored != sent || restored != sent) {
            std::fprintf(stderr, "FAIL: a copy changed a word equal to a host pointer\n");
            ++failures;
        }
    }
    cudaHostUnregister(registered);
    std::free(registered);

    // Small buffers share pages. Freeing some must leave the others usable from
    // the CPU, and later allocations may reuse the freed addresses.
    std::vector<std::uint32_t*> buffers(400, nullptr);
    std::size_t wrong = 0;
    for (std::uint32_t round = 0; round < 6; ++round) {
        for (std::uint32_t i = round % 3; i < buffers.size(); i += 3) {
            const std::size_t words = 1 + (i * 977 + round * 131) % 9000;
            if (buffers[i] != nullptr) cudaFreeHost(buffers[i]);
            void* fresh = nullptr;
            if (cudaMallocHost(&fresh, (words + 1) * 4) != cudaSuccess) return 1;
            buffers[i] = static_cast<std::uint32_t*>(fresh);
            buffers[i][0] = static_cast<std::uint32_t>(words);
            buffers[i][words] = i;
        }
        for (std::uint32_t i = 0; i < buffers.size(); ++i) {
            if (buffers[i] == nullptr) continue;
            std::uint32_t last = 0;
            const std::uint32_t words = buffers[i][0];
            cudaMemcpy(&last, buffers[i] + words, 4, cudaMemcpyHostToHost);
            wrong += last != i || buffers[i][words] != i;
        }
    }
    for (std::uint32_t* buffer : buffers) cudaFreeHost(buffer);
    if (wrong != 0) {
        std::fprintf(stderr, "FAIL: %zu small buffers lost their contents\n", wrong);
        ++failures;
    }

    cudaFreeHost(pinned);
    cudaFree(device);
    cudaFree(arena);
    if (failures != 0) return 1;
    std::printf("PASS: host-to-device copies keep integers and pointers intact\n");
    return 0;
}
