/** @file feature_schema.c
 *  @brief Validate and apply a constant feature to matrix views. */

#include <datamunge/base/alloc.h>
#include <datamunge/nn/feature_schema.h>
#include <datamunge/nn/host_storage.h>
#include <math.h>

#include "dtype_impl.h"

/** @brief Validate a feature descriptor. */
static datamunge_status check_rule(datamunge_nn_ConstantFeature feature) {
  if (feature.column < 0 || !isfinite(feature.value))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ConstantFeature: invalid index or value");
  return DATAMUNGE_OK;
}

/** @brief Validate the rule and matrix geometry, without accessing its data. */
static datamunge_status check_matrix(
    datamunge_nn_ConstantFeature feature,
    datamunge_nn_TensorLayout    matrix) {
  DATAMUNGE_TRY(check_rule(feature));
  if (matrix.rank != 2 || !matrix.shape || matrix.shape[0] < 0 ||
      matrix.shape[1] <= feature.column || !datamunge_nn_dtype_is_floating(matrix.dtype))
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "ConstantFeature: expected a floating-point feature matrix");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_constant_feature_init(
    int64_t                       column,
    double                        value,
    datamunge_nn_ConstantFeature* out) {
  const datamunge_nn_ConstantFeature feature = {column, value};
  DATAMUNGE_TRY(check_rule(feature));
  if (!out)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "ConstantFeature: missing rule output");
  *out = feature;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_constant_feature_plan(
    datamunge_nn_ConstantFeature    feature,
    datamunge_nn_TensorLayout       matrix,
    datamunge_nn_FeatureProjection* out) {
  DATAMUNGE_TRY(check_matrix(feature, matrix));
  if (!out)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "ConstantFeature: missing projection output");
  datamunge_nn_FeatureProjection projection = {0};
  if (feature.column > 0)
    projection.slices[projection.count++] = (datamunge_nn_FeatureSlice){0, feature.column, false};
  const int64_t after                   = feature.column + 1;
  projection.slices[projection.count++] = (datamunge_nn_FeatureSlice){feature.column, after, true};
  if (after < matrix.shape[1])
    projection.slices[projection.count++] =
        (datamunge_nn_FeatureSlice){after, matrix.shape[1], false};
  *out = projection;
  return DATAMUNGE_OK;
}

/** @brief Count or fill the matching indices in logical row order. */
static size_t matching_rows(
    const void* storage,
    int64_t     first,
    int64_t     step,
    int64_t     rows,
    int         dtype,
    size_t      bytes,
    double      value,
    int64_t*    out) {
  const unsigned char* base  = storage;
  size_t               count = 0;
  for (int64_t row = 0; row < rows; ++row) {
    const unsigned char* element = base + (size_t)(first + row * step) * bytes;
    if (datamunge_nn_dtype_read_f64_inline(element, dtype) == value) {
      if (out)
        out[count] = row;
      ++count;
    }
  }
  return count;
}

datamunge_status datamunge_nn_constant_feature_rows(
    datamunge_nn_ConstantFeature feature,
    const void*                  storage,
    datamunge_nn_TensorLayout    matrix,
    int64_t**                    out,
    size_t*                      count) {
  DATAMUNGE_TRY(check_matrix(feature, matrix));
  if (!out || !count || (matrix.shape[0] > 0 && !storage))
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "ConstantFeature: missing row storage or output");

  const int64_t rows = matrix.shape[0];
  if (rows == 0) {
    *out   = NULL;
    *count = 0;
    return DATAMUNGE_OK;
  }

  const size_t                  bytes = datamunge_nn_dtype_size(matrix.dtype);
  const datamunge_nn_HostLayout host  = {matrix.storage_bytes, matrix.strides, matrix.offset};
  size_t                        begin, end;
  DATAMUNGE_TRY(datamunge_nn_view_interval(host, bytes, matrix.shape, 2, &begin, &end));
  const int64_t first =
      matrix.offset + (matrix.strides ? feature.column * matrix.strides[1] : feature.column);
  const int64_t step = matrix.strides ? matrix.strides[0] : matrix.shape[1];
  uint8_t       pattern[8];
  DATAMUNGE_TRY(datamunge_nn_dtype_scalar_pattern(matrix.dtype, feature.value, true, pattern));
  const double value = datamunge_nn_dtype_read_f64_inline(pattern, matrix.dtype);
  const size_t matches =
      matching_rows(storage, first, step, rows, matrix.dtype, bytes, value, NULL);
  if (matches > SIZE_MAX / sizeof(int64_t))
    return datamunge_error(DATAMUNGE_OVERFLOW, "ConstantFeature: row index buffer is too large");
  int64_t* indices = NULL;
  if (matches) {
    indices = datamunge_alloc(matches * sizeof *indices);
    if (!indices)
      return datamunge_error(DATAMUNGE_NO_MEMORY, "ConstantFeature: row index buffer");
    matching_rows(storage, first, step, rows, matrix.dtype, bytes, value, indices);
  }
  *out   = indices;
  *count = matches;
  return DATAMUNGE_OK;
}
