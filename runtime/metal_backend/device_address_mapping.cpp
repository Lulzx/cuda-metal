#include "device_address_mapping.h"

#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <unistd.h>

#include <mutex>
#include <unordered_map>

namespace cumetal::metal_backend {
namespace {

// Small buffers share their first and last pages with other buffers, so those
// pages are counted. Whole pages in between belong to one buffer.
struct SharedPage {
    std::uintptr_t cpu = 0;
    std::size_t users = 0;
};

std::mutex mapping_mutex;
std::unordered_map<std::uintptr_t, SharedPage> shared_pages;

struct Layout {
    std::uintptr_t first = 0;        // first page touched
    std::uintptr_t end = 0;          // end of the last page touched
    std::uintptr_t whole_begin = 0;  // pages the buffer fills completely
    std::uintptr_t whole_end = 0;
};

Layout layout_of(std::uintptr_t gpu, std::size_t size, std::uintptr_t page) {
    Layout layout;
    layout.first = gpu & ~(page - 1);
    layout.end = (gpu + size + page - 1) & ~(page - 1);
    layout.whole_begin = (gpu + page - 1) & ~(page - 1);
    layout.whole_end = (gpu + size) & ~(page - 1);
    if (layout.whole_end < layout.whole_begin) layout.whole_end = layout.whole_begin;
    return layout;
}

bool remap(std::uintptr_t cpu, std::uintptr_t gpu, std::size_t size) {
    mach_vm_address_t target = gpu;
    vm_prot_t current = VM_PROT_NONE;
    vm_prot_t maximum = VM_PROT_NONE;
    // Without VM_FLAGS_OVERWRITE this fails instead of replacing a mapping.
    if (mach_vm_remap(mach_task_self(), &target, size, 0, VM_FLAGS_FIXED, mach_task_self(), cpu,
                      /*copy=*/FALSE, &current, &maximum, VM_INHERIT_NONE) != KERN_SUCCESS) {
        return false;
    }
    constexpr vm_prot_t kReadWrite = VM_PROT_READ | VM_PROT_WRITE;
    if (target == gpu && (current & kReadWrite) == kReadWrite) return true;
    mach_vm_deallocate(mach_task_self(), target, size);
    return false;
}

void unmap(std::uintptr_t gpu, std::size_t size) {
    mach_vm_deallocate(mach_task_self(), gpu, size);
}

bool acquire_shared_page(std::uintptr_t cpu, std::uintptr_t gpu, std::size_t page) {
    const auto found = shared_pages.find(gpu);
    if (found != shared_pages.end()) {
        if (found->second.cpu != cpu) return false;
        ++found->second.users;
        return true;
    }
    if (!remap(cpu, gpu, page)) return false;
    shared_pages.emplace(gpu, SharedPage{.cpu = cpu, .users = 1});
    return true;
}

void release_shared_page(std::uintptr_t gpu, std::size_t page) {
    const auto found = shared_pages.find(gpu);
    if (found == shared_pages.end() || --found->second.users != 0) return;
    shared_pages.erase(found);
    unmap(gpu, page);
}

// Calls visit(page) for each page the buffer fills only partly.
template <typename Visit>
void for_each_partial_page(const Layout& layout, std::uintptr_t page, Visit visit) {
    for (std::uintptr_t at = layout.first; at < layout.end;) {
        if (at >= layout.whole_begin && at < layout.whole_end) {
            at = layout.whole_end;
            continue;
        }
        visit(at);
        at += page;
    }
}

}  // namespace

bool map_at_device_address(void* cpu, std::uintptr_t gpu, std::size_t size) {
    const std::uintptr_t page = static_cast<std::uintptr_t>(getpagesize());
    const std::uintptr_t cpu_base = reinterpret_cast<std::uintptr_t>(cpu);
    if (cpu == nullptr || gpu == 0 || size == 0 || (cpu_base & (page - 1)) != (gpu & (page - 1))) {
        return false;
    }
    if (cpu_base == gpu) return false;
    const Layout layout = layout_of(gpu, size, page);
    const auto cpu_of = [&](std::uintptr_t address) { return cpu_base - gpu + address; };

    std::lock_guard<std::mutex> lock(mapping_mutex);
    const std::size_t whole = layout.whole_end - layout.whole_begin;
    if (whole != 0 && !remap(cpu_of(layout.whole_begin), layout.whole_begin, whole)) return false;
    bool ok = true;
    std::uintptr_t failed_at = layout.end;
    for_each_partial_page(layout, page, [&](std::uintptr_t at) {
        if (ok && !acquire_shared_page(cpu_of(at), at, page)) {
            ok = false;
            failed_at = at;
        }
    });
    if (ok) return true;
    for_each_partial_page(layout, page, [&](std::uintptr_t at) {
        if (at < failed_at) release_shared_page(at, page);
    });
    if (whole != 0) unmap(layout.whole_begin, whole);
    return false;
}

void unmap_device_address(std::uintptr_t gpu, std::size_t size) {
    const std::uintptr_t page = static_cast<std::uintptr_t>(getpagesize());
    const Layout layout = layout_of(gpu, size, page);
    std::lock_guard<std::mutex> lock(mapping_mutex);
    if (layout.whole_end != layout.whole_begin) {
        unmap(layout.whole_begin, layout.whole_end - layout.whole_begin);
    }
    for_each_partial_page(layout, page, [&](std::uintptr_t at) { release_shared_page(at, page); });
}

}  // namespace cumetal::metal_backend
