/** @file host_storage_impl.h
 *  @brief Native row accumulation shared by storage, windows and indexed updates. */
#ifndef DATAMUNGE_NN_HOST_STORAGE_IMPL_H
#define DATAMUNGE_NN_HOST_STORAGE_IMPL_H

#include <datamunge/nn/host_storage.h>

DATAMUNGE_C_BEGIN

/** @brief Process a logical row with byte offsets and strides. */
typedef void (*datamunge_nn_HostRow)(
    unsigned char* dst, const unsigned char* src, size_t dst_offset, size_t src_offset,
    size_t count, size_t dst_stride, size_t src_stride);

/** @brief Compare two nonempty byte ranges without forming their end addresses. */
static inline bool datamunge_nn_host_ranges_overlap(
    const void* a, size_t a_bytes, const void* b, size_t b_bytes) {
  const uintptr_t first = (uintptr_t)a, second = (uintptr_t)b;
  return first <= second ? second - first < a_bytes : first - second < b_bytes;
}

/** @brief Select the addition kernel for the supplied dtype, or null for an invalid dtype. */
DATAMUNGE_C_API datamunge_nn_HostRow datamunge_nn_host_accumulator(int dtype);

DATAMUNGE_C_END
#endif
