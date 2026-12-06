/** @file views_impl.h
 *  @brief Hot byte-range calculation for already validated Tensor views. */
#ifndef DATAMUNGE_NN_VIEWS_IMPL_H
#define DATAMUNGE_NN_VIEWS_IMPL_H

#include <datamunge/nn/views.h>

/** @brief Find the byte range of a validated view, or return false when empty.
 *  Offsets remain in the original backing allocation, including for negative strides. */
static inline bool datamunge_nn_view_range_inline(
    const int64_t* shape, const int64_t* strides, size_t rank, size_t width, int64_t offset,
    size_t* first, size_t* end) {
  size_t lo = (size_t)offset, hi = lo;
  for (size_t i = 0; i < rank; ++i) {
    if (!shape[i])
      return false;
    const size_t distance = (size_t)(shape[i] - 1) * (size_t)strides[i];
    if (strides[i] < 0)
      lo += distance;
    else
      hi += distance;
  }
  *first = lo * width;
  *end = (hi + 1) * width;
  return true;
}

#endif
