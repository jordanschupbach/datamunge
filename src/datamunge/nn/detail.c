/** @file detail.c
 *  @brief C entry point for tensor kernel layout helpers. */

#include "detail_impl.h"

int64_t datamunge_nn_uniform_row_stride(const int64_t* shape, const int64_t* strides, size_t rank) {
  if (!shape || !strides || !rank)
    return -1;
  for (size_t axis = 0; axis < rank; ++axis)
    if (shape[axis] < 0)
      return -1;
  return datamunge_nn_uniform_row_stride_inline(shape, strides, rank);
}
