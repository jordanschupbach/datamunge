/** @file channel_pruning.c
 *  @brief Native floating convolution filter ranking and finite-value validation. */

#include <datamunge/base/alloc.h>
#include <datamunge/nn/channel_pruning.h>
#include <datamunge/nn/host_storage.h>
#include <datamunge/nn/index.h>
#include <datamunge/nn/shape.h>
#include <math.h>

#include "dtype_impl.h"

/** @brief Report invalid convolution geometry, dtype, storage or element values. */
static datamunge_status bad_inputs(void) {
  return datamunge_error(
      DATAMUNGE_INVALID_ARGUMENT,
      "prune_conv_channels: expected compatible finite CPU kernels and bias");
}

/** @brief Validate one nonempty CPU view and return its size and physical strides. */
static datamunge_status view_size(datamunge_nn_PruneInput view, size_t rank, int64_t* count) {
  const datamunge_nn_TensorLayout layout = view.layout;
  if (!view.storage || !layout.shape || layout.rank != rank)
    return bad_inputs();
  DATAMUNGE_TRY(datamunge_nn_shape_numel(layout.shape, rank, count));
  if (!*count)
    return bad_inputs();
  const datamunge_nn_HostLayout host = {layout.storage_bytes, layout.strides, layout.offset};
  size_t                        begin, end;
  return datamunge_nn_view_interval(
      host, datamunge_nn_dtype_size(layout.dtype), layout.shape, rank, &begin, &end);
}

/** @brief Validate a logical row and accumulate scores when requested.
 *  The validated view interval ensures every addressed byte is in storage. */
static inline datamunge_status scan_row(
    const unsigned char* base,
    int64_t              origin,
    int64_t              stride,
    int64_t              count,
    int                  dtype,
    size_t               bytes,
    double*              scores) {
  const size_t step   = (size_t)stride * bytes;
  size_t       offset = (size_t)origin * bytes;
  if (!scores) {
    for (int64_t i = 0; i < count; ++i, offset += step)
      if (!isfinite(datamunge_nn_dtype_read_f64_inline(base + offset, dtype)))
        return bad_inputs();
  } else {
    for (int64_t i = 0; i < count; ++i, offset += step) {
      const double value = datamunge_nn_dtype_read_f64_inline(base + offset, dtype);
      if (!isfinite(value))
        return bad_inputs();
      scores[i] += fabs(value);
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Walk logical rows in order, retaining summation order for each channel. */
static datamunge_status scan(datamunge_nn_PruneInput view, int64_t count, double* scores) {
  const datamunge_nn_TensorLayout layout = view.layout;
  const size_t                    bytes  = datamunge_nn_dtype_size(layout.dtype);
  const unsigned char*            base   = view.storage;
  const int64_t                   hidden = layout.shape[layout.rank - 1];
  if (!layout.strides ||
      datamunge_nn_shape_is_contiguous(layout.shape, layout.strides, layout.rank)) {
    if (!scores)
      return scan_row(base, layout.offset, 1, count, layout.dtype, bytes, NULL);
    for (int64_t i = 0; i < count / hidden; ++i)
      DATAMUNGE_TRY(
          scan_row(base, layout.offset + i * hidden, 1, hidden, layout.dtype, bytes, scores));
    return DATAMUNGE_OK;
  }

  const int64_t* stride = layout.strides;
  if (layout.rank == 1)
    return scan_row(base, layout.offset, stride[0], hidden, layout.dtype, bytes, scores);
  for (int64_t i = 0; i < layout.shape[0]; ++i) {
    const int64_t plane = layout.offset + i * stride[0];
    for (int64_t j = 0; j < layout.shape[1]; ++j) {
      const int64_t line = plane + j * stride[1];
      for (int64_t k = 0; k < layout.shape[2]; ++k) {
        const int64_t row = line + k * stride[2];
        DATAMUNGE_TRY(scan_row(base, row, stride[3], hidden, layout.dtype, bytes, scores));
      }
    }
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_prune_conv_channels(
    datamunge_nn_PruneInput first,
    datamunge_nn_PruneInput bias,
    datamunge_nn_PruneInput second,
    int64_t                 keep,
    int32_t**               out) {
  if (!out || !datamunge_nn_dtype_is_floating(first.layout.dtype) ||
      bias.layout.dtype != first.layout.dtype || second.layout.dtype != first.layout.dtype ||
      first.layout.rank != 4 || second.layout.rank != 4 || bias.layout.rank != 1 ||
      !first.layout.shape || !bias.layout.shape || !second.layout.shape)
    return bad_inputs();
  const int64_t hidden = first.layout.shape[3];
  if (hidden < 1 || hidden > INT32_MAX || keep < 1 || keep > hidden ||
      bias.layout.shape[0] != hidden || second.layout.shape[2] != hidden)
    return bad_inputs();

  int64_t first_count, bias_count, second_count;
  DATAMUNGE_TRY(view_size(first, 4, &first_count));
  DATAMUNGE_TRY(view_size(bias, 1, &bias_count));
  DATAMUNGE_TRY(view_size(second, 4, &second_count));
  if ((uint64_t)hidden > SIZE_MAX / sizeof(double) || (uint64_t)keep > SIZE_MAX / sizeof(int64_t))
    return datamunge_error(DATAMUNGE_OVERFLOW, "prune_conv_channels: ranking workspace too large");

  double  local_scores[128] = {0};
  double* scores = hidden <= 128 ? local_scores : datamunge_calloc((size_t)hidden, sizeof *scores);
  if (!scores)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "prune_conv_channels: filter scores");
  datamunge_status status = scan(first, first_count, hidden > 1 ? scores : NULL);
  if (status == DATAMUNGE_OK)
    status = scan(bias, bias_count, NULL);
  if (status == DATAMUNGE_OK)
    status = scan(second, second_count, NULL);

  int32_t* indices = NULL;
  if (status == DATAMUNGE_OK) {
    int64_t  local_order[128] = {0};
    int64_t* order = keep <= 128 ? local_order : datamunge_alloc((size_t)keep * sizeof *order);
    indices        = datamunge_alloc((size_t)keep * sizeof *indices);
    if (!order || !indices)
      status = datamunge_error(DATAMUNGE_NO_MEMORY, "prune_conv_channels: retained indices");
    else if (hidden > 1)
      status = datamunge_nn_sort_indices(
          scores, 1, (size_t)hidden, (size_t)keep, DATAMUNGE_NN_FLOAT64, true, order);
    if (status == DATAMUNGE_OK)
      for (int64_t i = 0; i < keep; ++i)
        indices[i] = (int32_t)order[i];
    if (order != local_order)
      datamunge_free(order);
  }
  if (scores != local_scores)
    datamunge_free(scores);
  if (status == DATAMUNGE_OK)
    *out = indices;
  else
    datamunge_free(indices);
  return status;
}
