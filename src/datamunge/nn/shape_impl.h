/** @file shape_impl.h
 *  @brief Inline shape kernels for callers that already checked their buffers. */
#ifndef DATAMUNGE_NN_SHAPE_IMPL_H
#define DATAMUNGE_NN_SHAPE_IMPL_H

#include <datamunge/nn/shape.h>
#include <inttypes.h>

/** @brief Count elements after checking the input and output pointers. */
static inline datamunge_status
datamunge_nn_shape_numel_inline(const int64_t* shape, size_t rank, int64_t* out) {
  bool zero = false;
  for (size_t i = 0; i < rank; ++i) {
    if (shape[i] < 0)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "negative tensor dimension");
    zero = zero || shape[i] == 0;
  }
  int64_t count = 1;
  if (zero)
    count = 0;
  else
    for (size_t i = 0; i < rank; ++i) {
      if (count > INT64_MAX / shape[i])
        return datamunge_error(DATAMUNGE_OVERFLOW, "tensor element count overflow");
      count *= shape[i];
    }
  *out = count;
  return DATAMUNGE_OK;
}

/** @brief Compute dense strides after checking the input and output pointers. */
static inline datamunge_status
datamunge_nn_contiguous_strides_inline(const int64_t* shape, size_t rank, int64_t* out) {
  int64_t stride = 1;
  for (size_t i = rank; i-- > 0;) {
    out[i] = stride;
    if (shape[i] < 0)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "negative tensor dimension");
    const int64_t dimension = shape[i] > 1 ? shape[i] : 1;
    if (stride > INT64_MAX / dimension)
      return datamunge_error(DATAMUNGE_OVERFLOW, "tensor stride overflow");
    stride *= dimension;
  }
  return DATAMUNGE_OK;
}

/** @brief Check dense layout. Tensor callers supply dimensions of validated extent. */
static inline bool datamunge_nn_shape_is_contiguous_inline(
    const int64_t* shape,
    const int64_t* strides,
    size_t         rank,
    bool           validate_extent) {
  uint64_t expected = 1;
  for (size_t i = rank; i-- > 0;) {
    if (shape[i] == 1)
      continue;
    if ((uint64_t)strides[i] != expected || (validate_extent && shape[i] < 0))
      return false;
    /* The product for the leading axis is never used as a stride. */
    if (validate_extent && (expected | (uint64_t)shape[i]) > INT32_MAX && shape[i] > 0 &&
        expected > (uint64_t)(INT64_MAX / shape[i])) {
      while (i > 0)
        if (shape[--i] != 1)
          return false;
      return true;
    }
    expected *= (uint64_t)shape[i];
  }
  return true;
}

/** @brief Broadcast dimensions into a preallocated result after checking the buffers. */
static inline datamunge_status datamunge_nn_broadcast_shapes_inline(
    const int64_t* a,
    size_t         a_rank,
    const int64_t* b,
    size_t         b_rank,
    int64_t*       out) {
  const size_t rank   = a_rank > b_rank ? a_rank : b_rank;
  const size_t a_lead = rank - a_rank, b_lead = rank - b_rank;
  for (size_t i = 0; i < rank; ++i) {
    const int64_t da = i < a_lead ? 1 : a[i - a_lead];
    const int64_t db = i < b_lead ? 1 : b[i - b_lead];
    if (da != db && da != 1 && db != 1)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "cannot broadcast incompatible shapes");
    out[i] = da == 1 ? db : da;
  }
  return DATAMUNGE_OK;
}

/** @brief Normalize an axis for a valid rank that fits int64_t. */
static inline datamunge_status
datamunge_nn_shape_axis_inline(int64_t axis, size_t rank, const char* operation, size_t* out) {
  const int64_t position = axis < 0 ? axis + (int64_t)rank : axis;
  if (position < 0 || (uint64_t)position >= rank)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT,
        "%s: axis %" PRId64 " out of range for rank %zu",
        operation,
        axis,
        rank);
  *out = (size_t)position;
  return DATAMUNGE_OK;
}

/** @brief Write the strides aligned with existing source axes. */
static inline void datamunge_nn_shape_broadcast_tail_strides_inline(
    datamunge_nn_ShapeSpan source, const int64_t* strides, int64_t* out) {
  for (size_t i = 0; i < source.rank; ++i)
    out[i] = source.dims[i] == 1 ? 0 : strides[i];
}

/** @brief Write strides after the caller verified broadcast compatibility and buffer sizes. */
static inline void datamunge_nn_shape_broadcast_strides_inline(
    datamunge_nn_ShapeSpan source,
    const int64_t*         strides,
    size_t                 target_rank,
    int64_t*               out) {
  const size_t lead = target_rank - source.rank;
  for (size_t i = 0; i < lead; ++i)
    out[i] = 0;
  if (source.rank)
    datamunge_nn_shape_broadcast_tail_strides_inline(source, strides, out + lead);
}

/** @brief Fill preallocated slices that preserve all original dimensions. */
static inline void datamunge_nn_shape_full_slices_inline(
    datamunge_nn_ShapeSpan  source,
    datamunge_nn_AxisSlice* out) {
  for (size_t i = 0; i < source.rank; ++i) {
    out[i].start = 0;
    out[i].step  = 1;
    out[i].count = source.dims[i];
  }
}

DATAMUNGE_C_BEGIN

struct datamunge_text_buffer;

/** @brief Append signed dimensions in the Tensor diagnostic format. */
void datamunge_nn_shape_append_text(
    struct datamunge_text_buffer* message, datamunge_nn_ShapeSpan shape);

/** @brief Publish a shape diagnostic and release its temporary text. */
datamunge_status datamunge_nn_shape_message(struct datamunge_text_buffer* message);

DATAMUNGE_C_END

#endif
