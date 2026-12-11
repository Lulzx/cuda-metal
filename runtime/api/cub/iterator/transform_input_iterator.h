#pragma once
// CuMetal CUB shim: TransformInputIterator.

#include <cuda_runtime.h>
#include <cstddef>
#include <iterator>

namespace cub {

template <typename ValueType, typename ConversionOp, typename InputIteratorT,
          typename OffsetT = ptrdiff_t>
class TransformInputIterator {
public:
    using self_type = TransformInputIterator;
    using difference_type = OffsetT;
    using value_type = ValueType;
    using pointer = ValueType*;
    using reference = ValueType;
    using iterator_category = std::random_access_iterator_tag;

    mutable ConversionOp conversion_op;
    InputIteratorT input_itr;

    __host__ __device__ __forceinline__ TransformInputIterator(InputIteratorT input_itr,
                                                               ConversionOp conversion_op)
        : conversion_op(conversion_op), input_itr(input_itr) {}

    __host__ __device__ __forceinline__ self_type operator++(int) {
        self_type retval = *this;
        ++input_itr;
        return retval;
    }

    __host__ __device__ __forceinline__ self_type operator++() {
        ++input_itr;
        return *this;
    }

    __host__ __device__ __forceinline__ reference operator*() const {
        return conversion_op(*input_itr);
    }

    template <typename Distance>
    __host__ __device__ __forceinline__ self_type operator+(Distance n) const {
        return self_type(input_itr + n, conversion_op);
    }

    template <typename Distance>
    __host__ __device__ __forceinline__ self_type& operator+=(Distance n) {
        input_itr += n;
        return *this;
    }

    template <typename Distance>
    __host__ __device__ __forceinline__ self_type operator-(Distance n) const {
        return self_type(input_itr - n, conversion_op);
    }

    template <typename Distance>
    __host__ __device__ __forceinline__ self_type& operator-=(Distance n) {
        input_itr -= n;
        return *this;
    }

    __host__ __device__ __forceinline__ difference_type operator-(self_type other) const {
        return static_cast<difference_type>(input_itr - other.input_itr);
    }

    template <typename Distance>
    __host__ __device__ __forceinline__ reference operator[](Distance n) const {
        return conversion_op(input_itr[n]);
    }

    __host__ __device__ __forceinline__ bool operator==(const self_type& rhs) const {
        return input_itr == rhs.input_itr;
    }

    __host__ __device__ __forceinline__ bool operator!=(const self_type& rhs) const {
        return input_itr != rhs.input_itr;
    }
};

}  // namespace cub
