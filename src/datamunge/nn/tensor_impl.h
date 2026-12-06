/** @file tensor_impl.h
 *  @brief Shared hot path for tensor indexing. */
#ifndef DATAMUNGE_NN_TENSOR_IMPL_H
#define DATAMUNGE_NN_TENSOR_IMPL_H

#include <datamunge/nn/host_storage.h>
#include <datamunge/nn/tensor.h>
#include "dtype_impl.h"

DATAMUNGE_C_BEGIN

/** @brief Copy host values and advance a shared target storage version on success. */
datamunge_status datamunge_nn_tensor_copy_host(
    void* target, datamunge_nn_TensorLayout target_layout, const void* source,
    datamunge_nn_TensorLayout source_layout, bool aliases, uint64_t* version);

DATAMUNGE_C_END

/** @brief Check whether a source shape broadcasts exactly to a target shape. */
static inline bool datamunge_nn_tensor_broadcasts_into(
    const int64_t* source, size_t source_rank, const int64_t* target, size_t target_rank) {
  if (source_rank > target_rank)
    return false;
  const size_t leading = target_rank - source_rank;
  for (size_t i = 0; i < source_rank; ++i)
    if (source[i] != 1 && source[i] != target[leading + i])
      return false;
  return true;
}

/** @brief Advance the caller-synchronized storage version with unsigned wraparound. */
static inline void datamunge_nn_tensor_advance_version(uint64_t* version, uint64_t count) {
  *version += count;
}

/** @brief Fill a host layout and advance a shared version only on success. */
static inline datamunge_status datamunge_nn_tensor_fill_host(
    void* storage, datamunge_nn_TensorLayout layout, double value, uint64_t* version) {
  const size_t width = datamunge_nn_dtype_size_inline(layout.dtype);
  uint8_t pattern[8];
  DATAMUNGE_TRY(datamunge_nn_dtype_scalar_pattern_inline(layout.dtype, value, false, pattern));
  const datamunge_nn_HostLayout target = {layout.storage_bytes, layout.strides, layout.offset};
  DATAMUNGE_TRY(datamunge_nn_host_fill(storage, target, pattern, width, layout.shape, layout.rank));
  datamunge_nn_tensor_advance_version(version, 1);
  return DATAMUNGE_OK;
}

/** @brief Borrow the common short renderings of a validated empty tensor. */
static inline const char* datamunge_nn_tensor_empty_text(
    const int64_t* shape, size_t rank, int64_t max_elements) {
  if (!shape[0])
    return "[]";
  if (rank < 2 || shape[1] != 0)
    return NULL;
  static const char* const short_lists[] = {
      "[]", "[[]]", "[[], []]", "[[], [], []]", "[[], [], [], []]",
      "[[], [], [], [], []]", "[[], [], [], [], [], []]",
  };
  if (shape[0] <= 6)
    return short_lists[shape[0]];
  return max_elements < 0 ? "[[], [], [], ..., [], [], []]" : NULL;
}

/** @brief Resolve a checked logical index without a call through the shared library. */
static inline datamunge_status datamunge_nn_tensor_byte_offset_inline(
    datamunge_nn_TensorLayout layout, const int64_t* index, size_t count, size_t* out) {
  if (count != layout.rank)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT,
        "Tensor::at: index has %zu entries for a rank %zu tensor", count, layout.rank);
  const size_t width = datamunge_nn_dtype_size_inline(layout.dtype);
  if (!out || !width || (count && (!index || !layout.shape || !layout.strides)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "Tensor::at: invalid layout or index");
  int64_t offset = layout.offset;
  for (size_t axis = 0; axis < count; ++axis) {
    const int64_t dimension = layout.shape[axis];
    if (dimension <= 0)
      return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "Tensor::at: index out of range");
    const int64_t i = index[axis] < 0 ? index[axis] + dimension : index[axis];
    if (i < 0 || i >= dimension)
      return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "Tensor::at: index out of range");
    const int64_t step = layout.strides[axis];
#if defined(__GNUC__) || defined(__clang__)
    int64_t delta;
    if (__builtin_mul_overflow(i, step, &delta) || __builtin_add_overflow(offset, delta, &offset))
      return datamunge_error(DATAMUNGE_OVERFLOW, "Tensor::at: element offset overflow");
#else
    if (i && (step > INT64_MAX / i || step < INT64_MIN / i))
      return datamunge_error(DATAMUNGE_OVERFLOW, "Tensor::at: element offset overflow");
    const int64_t delta = i * step;
    if ((delta > 0 && offset > INT64_MAX - delta) || (delta < 0 && offset < INT64_MIN - delta))
      return datamunge_error(DATAMUNGE_OVERFLOW, "Tensor::at: element offset overflow");
    offset += delta;
#endif
  }
  if (offset < 0 || (uint64_t)offset >= layout.storage_bytes / width)
    return datamunge_error(DATAMUNGE_OUT_OF_RANGE, "Tensor::at: storage offset out of range");
  *out = (size_t)offset * width;
  return DATAMUNGE_OK;
}

#endif
