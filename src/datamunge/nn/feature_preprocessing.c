/** @file feature_preprocessing.c
 *  @brief Native column moments, standardization, interval lookup and categorical hashing. */
#include <datamunge/base/alloc.h>
#include <datamunge/nn/detail/farmhash_fingerprint.h>
#include <datamunge/nn/feature_preprocessing.h>
#include <datamunge/nn/reduce.h>

#include "dtype_impl.h"

#include <math.h>

/** @brief Validate a packed matrix's element and byte extents. */
static datamunge_status matrix_extent(int64_t rows, int64_t columns, size_t width, size_t* count) {
  if (!rows || !columns) {
    *count = 0;
    return DATAMUNGE_OK;
  }
  if (rows > INT64_MAX / columns || (uint64_t)rows > SIZE_MAX / width / (uint64_t)columns)
    return datamunge_error(DATAMUNGE_OVERFLOW, "feature matrix extent overflow");
  *count = (size_t)(rows * columns);
  return DATAMUNGE_OK;
}

/** @brief Check all matrix values before computing any floating moment. */
#define CHECK_FINITE(NAME, T)                                                       \
  static bool NAME(const T* values, size_t count) {                                 \
    for (size_t i = 0; i < count; ++i)                                              \
      if (!isfinite(values[i])) return false;                                       \
    return true;                                                                   \
  }

CHECK_FINITE(all_finite_f32, float)
CHECK_FINITE(all_finite_f64, double)
#undef CHECK_FINITE

/** @brief Use the existing sum kernels to preserve layout-dependent reduction order. */
#define FIT_FEATURES(NAME, T, DT, SQRT, FINITE)                                       \
  static datamunge_status NAME(                                                      \
      const T* restrict input, int64_t rows, int64_t columns, bool feature_major,      \
      T* restrict mean, T* restrict scale, T* restrict work) {                         \
    DATAMUNGE_TRY(datamunge_nn_reduce_packed(                                          \
        input, mean, DT, columns, rows, !feature_major && columns > 1, DATAMUNGE_NN_SUM)); \
    const T divisor = (T)(double)rows;                                                 \
    for (int64_t c = 0; c < columns; ++c) mean[c] /= divisor;                          \
    if (!FINITE(mean, (size_t)columns))                                                \
      return datamunge_error(DATAMUNGE_OVERFLOW, "feature standardizer moments overflowed"); \
    if (feature_major) {                                                              \
      for (int64_t c = 0; c < columns; ++c)                                          \
        for (int64_t r = 0; r < rows; ++r) {                                          \
          const T centered = input[c * rows + r] - mean[c];                          \
          work[r * columns + c] = centered * centered;                              \
        }                                                                            \
    } else {                                                                         \
      for (int64_t r = 0; r < rows; ++r)                                             \
        for (int64_t c = 0; c < columns; ++c) {                                       \
          const int64_t i = r * columns + c;                                         \
          const T centered = input[i] - mean[c];                                      \
          work[i] = centered * centered;                                             \
        }                                                                            \
    }                                                                                \
    DATAMUNGE_TRY(datamunge_nn_reduce_packed(                                          \
        work, scale, DT, columns, rows, columns > 1, DATAMUNGE_NN_SUM));               \
    for (int64_t c = 0; c < columns; ++c) {                                           \
      const T variance = scale[c] / divisor;                                         \
      if (!isfinite(variance))                                                       \
        return datamunge_error(DATAMUNGE_OVERFLOW, "feature standardizer moments overflowed"); \
      scale[c] = variance > 0 ? SQRT(variance) : (T)1;                                \
    }                                                                                \
    return DATAMUNGE_OK;                                                              \
  }

FIT_FEATURES(fit_f32, float, DATAMUNGE_NN_FLOAT32, sqrtf, all_finite_f32)
FIT_FEATURES(fit_f64, double, DATAMUNGE_NN_FLOAT64, sqrt, all_finite_f64)
#undef FIT_FEATURES

datamunge_status datamunge_nn_fit_feature_standardizer(
    const void* input, int dtype, int64_t rows, int64_t columns, bool feature_major, void* mean, void* scale) {
  if (rows < 1 || columns < 1 || !input || !mean || !scale || !datamunge_nn_dtype_is_floating(dtype))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "feature standardizer requires finite nonempty floating rows");
  const size_t width = datamunge_nn_dtype_size_inline(dtype);
  size_t count = 0;
  DATAMUNGE_TRY(matrix_extent(rows, columns, width, &count));
  const bool single = dtype == DATAMUNGE_NN_FLOAT32;
  if (!(single ? all_finite_f32(input, count) : all_finite_f64(input, count)))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "feature standardizer requires finite nonempty floating rows");

  union { float single[128]; double wide[128]; } local;
  void* local_buffer = single ? (void*)local.single : (void*)local.wide;
  void* work = count <= 128 ? local_buffer : datamunge_alloc(count * width);
  if (!work)
    return datamunge_error(DATAMUNGE_NO_MEMORY, "cannot allocate feature standardizer workspace");
  const datamunge_status status = single ? fit_f32(input, rows, columns, feature_major, mean, scale, work)
                                        : fit_f64(input, rows, columns, feature_major, mean, scale, work);
  if (work != local_buffer) datamunge_free(work);
  return status;
}

/** @brief Apply a column-wise subtraction followed by division in the original dtype. */
#define STANDARDIZE(NAME, T)                                                             \
  static void NAME(const T* restrict input, int64_t rows, int64_t columns,                 \
                   const T* mean, const T* scale, T* restrict out) {                      \
    for (int64_t r = 0; r < rows; ++r)                                                     \
      for (int64_t c = 0; c < columns; ++c) {                                              \
        const int64_t i = r * columns + c;                                                 \
        const T centered = input[i] - mean[c];                                             \
        out[i] = centered / scale[c];                                                     \
      }                                                                                   \
  }

STANDARDIZE(standardize_f32, float)
STANDARDIZE(standardize_f64, double)
#undef STANDARDIZE

datamunge_status datamunge_nn_standardize_features(
    const void* input, int dtype, int64_t rows, int64_t columns,
    const void* mean, const void* scale, void* output) {
  if (rows < 0 || columns < 0 || !datamunge_nn_dtype_is_floating(dtype))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "incompatible feature standardization geometry");
  size_t count = 0;
  DATAMUNGE_TRY(matrix_extent(rows, columns, datamunge_nn_dtype_size_inline(dtype), &count));
  if (!count) return DATAMUNGE_OK;
  if (!input || !mean || !scale || !output)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing feature standardization buffer");
  if (dtype == DATAMUNGE_NN_FLOAT32) standardize_f32(input, rows, columns, mean, scale, output);
  else standardize_f64(input, rows, columns, mean, scale, output);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_feature_check_boundaries(const double* boundaries, size_t count) {
  if ((count && !boundaries) || count > SIZE_MAX / sizeof *boundaries || count > INT64_MAX)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid feature values or bucket boundaries");
  for (size_t i = 0; i < count; ++i)
    if (!isfinite(boundaries[i]) || (i && boundaries[i - 1] >= boundaries[i]))
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid feature values or bucket boundaries");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_bucketize_features(
    const double* input, size_t count, const double* boundaries, size_t boundary_count, int64_t* out) {
  DATAMUNGE_TRY(datamunge_nn_feature_check_boundaries(boundaries, boundary_count));
  if ((!input || !out) && count)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "invalid feature values or bucket boundaries");
  if (count > SIZE_MAX / sizeof *input || count > SIZE_MAX / sizeof *out)
    return datamunge_error(DATAMUNGE_OVERFLOW, "feature bucket buffer extent overflow");
  for (size_t i = 0; i < count; ++i) {
    const double value = input[i];
    if (!isfinite(value)) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "nonfinite bucket value");
    size_t left = 0, right = boundary_count;
    while (left < right) {
      const size_t middle = left + (right - left) / 2;
      if (value < boundaries[middle]) right = middle;
      else left = middle + 1;
    }
    out[i] = (int64_t)left;
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_hash_feature_buckets(
    const datamunge_text* values, size_t count, int64_t buckets, int64_t* out) {
  if (buckets <= 0) return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "hash buckets must be positive");
  if (count && (!values || !out))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing feature hash buffer");
  if (count > SIZE_MAX / sizeof *values || count > SIZE_MAX / sizeof *out)
    return datamunge_error(DATAMUNGE_OVERFLOW, "feature hash buffer extent overflow");
  for (size_t i = 0; i < count; ++i) {
    if (values[i].size && !values[i].data)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "missing feature string");
    out[i] = (int64_t)(datamunge_nn_farmhash_fingerprint64(values[i].data, values[i].size) % (uint64_t)buckets);
  }
  return DATAMUNGE_OK;
}
