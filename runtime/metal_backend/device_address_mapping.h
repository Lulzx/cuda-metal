#pragma once

#include <cstddef>
#include <cstdint>

namespace cumetal::metal_backend {

// Maps `size` bytes of CPU-visible memory at `cpu` a second time, at the
// buffer's GPU virtual address, so one pointer value works on both sides and
// copies never have to guess which words are pointers. Returns false, leaving
// the address space unchanged, when the range is already in use.
bool map_at_device_address(void* cpu, std::uintptr_t gpu, std::size_t size);

// Undoes a successful map_at_device_address() with the same gpu and size. Must
// run before the buffer is released: Metal may then reuse the GPU address.
void unmap_device_address(std::uintptr_t gpu, std::size_t size);

}  // namespace cumetal::metal_backend
