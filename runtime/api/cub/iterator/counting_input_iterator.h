#pragma once
// CuMetal CUB shim: CountingInputIterator.

#include <cuda_runtime.h>
#include <cstddef>
#include <iterator>

namespace cub {

template <typename ValueType, typename OffsetT = ptrdiff_t>
class CountingInputIterator {
public:
    using self_type = CountingInputIterator;
    using difference_type = OffsetT;
    using value_type = ValueType;
    using pointer = ValueType*;
    using reference = ValueType;
    using iterator_category = std::random_access_iterator_tag;

    ValueType val;

    __host__ __device__ __forceinline__ explicit CountingInputIterator(const ValueType& val)
        : val(val) {}

    __host__ __device__ __forceinline__ self_type operator++(int) {
        self_type retval = *this;
        ++val;
        return retval;
    }

    __host__ __device__ __forceinline__ self_type operator++() {
        ++val;
        return *this;
    }

    __host__ __device__ __forceinline__ reference operator*() const { return val; }

    template <typename Distance>
    __host__ __device__ __forceinline__ self_type operator+(Distance n) const {
        return self_type(val + static_cast<ValueType>(n));
    }

    template <typename Distance>
    __host__ __device__ __forceinline__ self_type& operator+=(Distance n) {
        val += static_cast<ValueType>(n);
        return *this;
    }

    template <typename Distance>
    __host__ __device__ __forceinline__ self_type operator-(Distance n) const {
        return self_type(val - static_cast<ValueType>(n));
    }

    template <typename Distance>
    __host__ __device__ __forceinline__ self_type& operator-=(Distance n) {
        val -= static_cast<ValueType>(n);
        return *this;
    }

    __host__ __device__ __forceinline__ difference_type operator-(self_type other) const {
        return static_cast<difference_type>(val - other.val);
    }

    template <typename Distance>
    __host__ __device__ __forceinline__ reference operator[](Distance n) const {
        return val + static_cast<ValueType>(n);
    }

    __host__ __device__ __forceinline__ bool operator==(const self_type& rhs) const {
        return val == rhs.val;
    }

    __host__ __device__ __forceinline__ bool operator!=(const self_type& rhs) const {
        return val != rhs.val;
    }
};

}  // namespace cub
