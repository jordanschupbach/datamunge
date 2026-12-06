/** @file detail_impl.h
 *  @brief Shared implementation for native tensor kernel adapters. */
#ifndef DATAMUNGE_NN_DETAIL_IMPL_H
#define DATAMUNGE_NN_DETAIL_IMPL_H

#include <datamunge/nn/detail.h>

/** @brief Compute the row pitch for a tensor with validated dimensions and stride arrays. */
static inline int64_t
datamunge_nn_uniform_row_stride_inline(const int64_t* shape, const int64_t* strides, size_t rank) {
  if (!rank || strides[rank - 1] != 1)
    return -1;
  if (rank == 1)
    return shape[0];
  const int64_t pitch = strides[rank - 2];
  if (pitch < shape[rank - 1])
    return -1;
  for (size_t axis = 0; axis < rank - 2; ++axis) {
    const int64_t extent = shape[axis + 1], step = strides[axis + 1];
#if defined(__GNUC__) || defined(__clang__)
    int64_t span;
    if (__builtin_mul_overflow(extent, step, &span) || strides[axis] != span)
      return -1;
#else
    if (extent && (step > INT64_MAX / extent || step < INT64_MIN / extent))
      return -1;
    if (strides[axis] != extent * step)
      return -1;
#endif
  }
  return pitch;
}

#endif
