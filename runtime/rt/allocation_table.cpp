#include "allocation_table.h"

namespace cumetal::rt {

bool AllocationTable::insert(void* base,
                             std::size_t size,
                             AllocationKind kind,
                             unsigned int host_alloc_flags,
                             std::shared_ptr<metal_backend::Buffer> buffer,
                             std::string* error_message,
                             bool alias,
                             bool registered) {
    if (base == nullptr || size == 0 || buffer == nullptr) {
        if (error_message != nullptr) {
            *error_message = "allocation table insert received invalid arguments";
        }
        return false;
    }

    const std::uintptr_t address = reinterpret_cast<std::uintptr_t>(base);

    std::unique_lock lock(mutex_);

    auto next = entries_.lower_bound(address);
    if (next != entries_.end()) {
        const std::uintptr_t next_base = next->first;
        if (address + size > next_base) {
            if (error_message != nullptr) {
                *error_message = "allocation overlaps existing entry";
            }
            return false;
        }
    }

    if (next != entries_.begin()) {
        auto prev = next;
        --prev;
        const std::uintptr_t prev_base = prev->first;
        const std::size_t prev_size = prev->second.size;
        if (prev_base + prev_size > address) {
            if (error_message != nullptr) {
                *error_message = "allocation overlaps previous entry";
            }
            return false;
        }
    }

    entries_[address] = Entry{
        .size = size,
        .kind = kind,
        .host_alloc_flags = host_alloc_flags,
        .buffer = std::move(buffer),
        .alias = alias,
        .registered = registered,
    };
    generation_.fetch_add(1, std::memory_order_release);
    return true;
}

bool AllocationTable::erase(void* base) {
    if (base == nullptr) {
        return false;
    }

    const std::uintptr_t address = reinterpret_cast<std::uintptr_t>(base);
    std::unique_lock lock(mutex_);
    const auto found = entries_.find(address);
    if (found == entries_.end()) {
        return false;
    }

    const auto allocation = found->second.buffer;
    for (auto it = entries_.begin(); it != entries_.end();) {
        if (it->second.buffer == allocation) {
            it = entries_.erase(it);
        } else {
            ++it;
        }
    }
    generation_.fetch_add(1, std::memory_order_release);
    return true;
}

bool AllocationTable::resolve(const void* ptr, ResolvedAllocation* resolved) const {
    if (ptr == nullptr || resolved == nullptr) {
        return false;
    }

    const std::uintptr_t address = reinterpret_cast<std::uintptr_t>(ptr);

    // Thread-local 1-entry MRU: consecutive launches/memcpys almost always
    // resolve pointers into the same allocation. Valid only for the exact
    // table generation it was filled under; any insert/erase/clear bumps
    // the generation and invalidates it without taking the lock.
    struct MruCache {
        const AllocationTable* table = nullptr;
        std::uint64_t generation = 0;
        std::uintptr_t base = 0;
        std::uintptr_t end = 0;
        ResolvedAllocation proto;
    };
    static thread_local MruCache mru;
    const std::uint64_t generation = generation_.load(std::memory_order_acquire);
    if (mru.table == this && mru.generation == generation && address >= mru.base &&
        address < mru.end) {
        *resolved = mru.proto;
        resolved->offset = static_cast<std::size_t>(address - mru.base);
        resolved->remaining_size = static_cast<std::size_t>(mru.end - address);
        return true;
    }

    std::shared_lock lock(mutex_);
    auto upper = entries_.upper_bound(address);
    if (upper == entries_.begin()) {
        return false;
    }

    --upper;
    const std::uintptr_t base = upper->first;
    const Entry& entry = upper->second;

    if (address < base || address >= base + entry.size) {
        return false;
    }

    resolved->buffer = entry.buffer;
    resolved->offset = static_cast<std::size_t>(address - base);
    resolved->remaining_size = entry.size - resolved->offset;
    resolved->kind = entry.kind;
    resolved->host_alloc_flags = entry.host_alloc_flags;
    resolved->alias = entry.alias;
    resolved->registered = entry.registered;
    // Refill only if no mutation raced us while the lock was held.
    if (generation_.load(std::memory_order_acquire) == generation) {
        mru.table = this;
        mru.generation = generation;
        mru.base = base;
        mru.end = base + entry.size;
        mru.proto = *resolved;
    }
    return true;
}

bool AllocationTable::pointer_relocation_is_identity(bool to_device) const {
    std::shared_lock lock(mutex_);
    for (const auto& [base, entry] : entries_) {
        // Only public addresses are rewritten for the device, and only aliases
        // are rewritten for the host. Registered memory never is.
        if (entry.registered || entry.alias == to_device) continue;
        if (entry.buffer == nullptr) return false;
        const std::uintptr_t target =
            to_device ? entry.buffer->device_address()
                      : reinterpret_cast<std::uintptr_t>(entry.buffer->contents());
        if (target == 0 || target != base) return false;
    }
    return true;
}

std::vector<std::pair<std::uintptr_t, std::uintptr_t>> AllocationTable::snapshot_ranges() const {
    std::shared_lock lock(mutex_);
    std::vector<std::pair<std::uintptr_t, std::uintptr_t>> ranges;
    ranges.reserve(entries_.size());
    for (const auto& [base, entry] : entries_) {
        ranges.emplace_back(base, base + entry.size);
    }
    return ranges;
}

std::size_t AllocationTable::total_allocated_size() const {
    std::shared_lock lock(mutex_);
    std::size_t total = 0;
    for (const auto& [address, entry] : entries_) {
        (void)address;
        if (!entry.alias) {
            total += entry.size;
        }
    }
    return total;
}

void AllocationTable::clear() {
    std::unique_lock lock(mutex_);
    entries_.clear();
    generation_.fetch_add(1, std::memory_order_release);
}

}  // namespace cumetal::rt
