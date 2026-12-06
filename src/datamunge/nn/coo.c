/** @file coo.c
 *  @brief Native COO layout, coordinate validation, and sparse multiplication formula. */

#include <datamunge/nn/coo.h>
#include <datamunge/nn/host_storage.h>
#include <string.h>

/** @brief Report incompatible rectangular COO operands. */
static datamunge_status incompatible(void) {
  return datamunge_error(
      DATAMUNGE_INVALID_ARGUMENT, "coo_matmul: incompatible coordinates, weights or features");
}

/** @brief Reject undefined inputs at the same point as their first rank access. */
static datamunge_status undefined_operand(void) {
  return datamunge_error(DATAMUNGE_LOGIC_ERROR, "Tensor: use of an undefined tensor");
}

/** @brief Read either supported signed index type without rounding its integer bits. */
static inline int64_t read_index(const unsigned char* data, size_t width) {
  if (width == sizeof(int32_t)) {
    int32_t value;
    memcpy(&value, data, sizeof value);
    return value;
  }
  int64_t value;
  memcpy(&value, data, sizeof value);
  return value;
}

/** @brief Validate both axes directly on a signed-stride coordinate view. */
static datamunge_status check_coordinates(const datamunge_nn_CooProblem* p) {
  const datamunge_nn_TensorLayout view  = p->coordinate_layout;
  const int64_t                   edges = view.shape[0];
  if (!p->coordinates_cpu)
    return datamunge_error(
        DATAMUNGE_LOGIC_ERROR, "to_vector: transfer GPU tensors to an explicit CPU context first");
  if (edges == 0)
    return DATAMUNGE_OK;
  if (!p->coordinates)
    return incompatible();
  const size_t                  width = datamunge_nn_dtype_size(view.dtype);
  const datamunge_nn_HostLayout host  = {view.storage_bytes, view.strides, view.offset};
  size_t                        begin, end;
  DATAMUNGE_TRY(datamunge_nn_view_interval(host, width, view.shape, 2, &begin, &end));

  const int64_t        edge_stride   = view.strides ? view.strides[0] : 2;
  const int64_t        column_stride = view.strides ? view.strides[1] : 1;
  const unsigned char* data          = p->coordinates;
  for (int64_t i = 0; i < edges; ++i) {
    const int64_t at  = view.offset + i * edge_stride;
    const int64_t row = read_index(data + (size_t)at * width, width);
    const int64_t col = read_index(data + (size_t)(at + column_stride) * width, width);
    if (row < 0 || col < 0 || row >= p->rows || col >= p->columns)
      return datamunge_error(
          DATAMUNGE_OUT_OF_RANGE, "coo_matmul: coordinate outside declared shape");
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_coo_matmul(
    const datamunge_nn_CooProblem* p,
    const datamunge_nn_CooBackend* backend) {
  if (!p || !backend || !backend->apply || p->rows <= 0 || p->columns <= 0)
    return incompatible();
  if (!p->coordinates_defined)
    return undefined_operand();
  const datamunge_nn_TensorLayout coords = p->coordinate_layout;
  if (coords.rank != 2 || !coords.shape || coords.shape[0] < 0 || coords.shape[1] != 2 ||
      (coords.dtype != DATAMUNGE_NN_INT32 && coords.dtype != DATAMUNGE_NN_INT64))
    return incompatible();
  if (p->weights.dtype < 0)
    return undefined_operand();
  if (p->weights.shape.rank != 1 || !p->weights.shape.dims ||
      p->weights.shape.dims[0] != coords.shape[0] ||
      !datamunge_nn_dtype_is_floating(p->weights.dtype))
    return incompatible();

  if (p->features.dtype < 0)
    return undefined_operand();
  const int64_t input_rows  = p->transpose ? p->rows : p->columns;
  const int64_t output_rows = p->transpose ? p->columns : p->rows;
  if (p->features.shape.rank != 2 || !p->features.shape.dims ||
      p->features.shape.dims[0] != input_rows || p->features.shape.dims[1] <= 0 ||
      p->features.dtype != p->weights.dtype)
    return incompatible();

  DATAMUNGE_TRY(check_coordinates(p));
  const int64_t source = p->transpose ? 0 : 1;
  DATAMUNGE_TRY(backend->apply(backend->user, DATAMUNGE_NN_COO_SELECT_SOURCE, source, 0));
  DATAMUNGE_TRY(backend->apply(backend->user, DATAMUNGE_NN_COO_SELECT_RECEIVER, 1 - source, 0));
  DATAMUNGE_TRY(backend->apply(backend->user, DATAMUNGE_NN_COO_GATHER, 0, 0));
  DATAMUNGE_TRY(backend->apply(backend->user, DATAMUNGE_NN_COO_EXPAND_WEIGHTS, 0, 0));
  DATAMUNGE_TRY(backend->apply(backend->user, DATAMUNGE_NN_COO_SCALE_MESSAGES, 0, 0));
  DATAMUNGE_TRY(backend->apply(
      backend->user, DATAMUNGE_NN_COO_ZEROS, output_rows, p->features.shape.dims[1]));
  return backend->apply(backend->user, DATAMUNGE_NN_COO_ACCUMULATE, 0, 0);
}
