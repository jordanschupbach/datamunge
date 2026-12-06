/** @file positional_variants.c
 *  @brief Rotary frequencies, dense positional geometry and recorded feature formulas. */

#include <limits.h>
#include <math.h>
#include <string.h>

#include "conv_impl.h"
#include "positional_variants_impl.h"

/** @brief Value of pi rounded to the nearest double. */
static const double positional_pi = 0x1.921fb54442d18p+1;

/** @brief Check flattened double storage before allocating or indexing a table. */
static bool positional_double_size(int64_t rows, int64_t columns) {
  int64_t count;
  return conv_mul_i64(rows, columns, &count) && (uint64_t)count <= SIZE_MAX / sizeof(double);
}

datamunge_status datamunge_nn_rope_plan(
    int64_t                width,
    double                 base,
    int                    scaling,
    double                 factor,
    datamunge_nn_RopePlan* plan) {
  return datamunge_nn_rope_plan_inline(width, base, scaling, factor, plan);
}

datamunge_status datamunge_nn_rope_frequencies(const datamunge_nn_RopePlan* plan, double* output) {
  if (!plan || !output || plan->count < 1 || plan->count > INT64_MAX / 2 ||
      !positional_double_size(1, plan->count))
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "rope_inverse_frequencies: invalid output buffer");
  datamunge_nn_rope_frequencies_inline(plan, output);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_rotary_at_plan(
    datamunge_nn_ShapeSpan   input,
    size_t                   positions,
    size_t                   frequencies,
    datamunge_nn_RotaryPlan* plan) {
  if (input.rank < 2 || !input.dims)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "apply_rotary_at: x must be [..., T, d]");
  const int64_t rows = input.dims[input.rank - 2], width = input.dims[input.rank - 1];
  if (width < 0 || width % 2 || frequencies != (uint64_t)(width / 2))
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "apply_rotary_at: inv_freq must have d / 2 entries for even d");
  if (rows < 0 || positions != (uint64_t)rows)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "apply_rotary_at: need one position per row");
  if (!plan)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "apply_rotary_at: missing output plan");
  if (!positional_double_size(rows, width / 2))
    return datamunge_error(DATAMUNGE_OVERFLOW, "apply_rotary_at: table size overflow");
  *plan = (datamunge_nn_RotaryPlan){rows, width / 2};
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_rotary_at_tables(
    const datamunge_nn_RotaryPlan* plan,
    const double*                  positions,
    const double*                  frequencies,
    double*                        cosine,
    double*                        sine) {
  if (!plan || plan->rows < 0 || plan->pairs < 0)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "apply_rotary_at: invalid table shape");
  if (!positional_double_size(plan->rows, plan->pairs))
    return datamunge_error(DATAMUNGE_OVERFLOW, "apply_rotary_at: table size overflow");
  if (!plan->rows || !plan->pairs)
    return DATAMUNGE_OK;
  if (!positions || !frequencies || !cosine || !sine)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "apply_rotary_at: missing table buffer");
  for (int64_t t = 0; t < plan->rows; ++t)
    for (int64_t j = 0; j < plan->pairs; ++j) {
      const int64_t index = t * plan->pairs + j;
      const double  angle = positions[t] * frequencies[j];
      cosine[index]       = cos(angle);
      sine[index]         = sin(angle);
    }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_sinusoidal_grid_rows(
    int64_t  height,
    int64_t  width,
    int64_t  features,
    double   base,
    int64_t* rows) {
  if (features < 4 || features % 4)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "sinusoidal_encoding_2d: d must be a positive multiple of 4");
  if (height < 1 || width < 1)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "sinusoidal_encoding_2d: H and W must be >= 1");
  if (!isfinite(base) || base <= 0)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "sinusoidal_encoding: base must be positive");
  if (!rows)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "sinusoidal_encoding_2d: missing row count");
  int64_t count;
  if (!conv_mul_i64(height, width, &count) || !positional_double_size(count, features))
    return datamunge_error(DATAMUNGE_OVERFLOW, "sinusoidal_encoding_2d: table size overflow");
  *rows = count;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_sinusoidal_grid(
    int64_t height,
    int64_t width,
    int64_t features,
    double  base,
    double* output) {
  int64_t rows;
  DATAMUNGE_TRY(datamunge_nn_sinusoidal_grid_rows(height, width, features, base, &rows));
  if (!output)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "sinusoidal_encoding_2d: missing table buffer");
  const int64_t half  = features / 2;
  const size_t  bytes = (size_t)half * sizeof(double);
  for (int64_t r = 0; r < height; ++r) {
    double* line = output + r * width * features;
    datamunge_nn_sinusoidal_row(r, half, base, line);
    for (int64_t c = 0; c < width; ++c) {
      const int64_t column = c * features;
      double*       cell   = line + column;
      if (c)
        memcpy(cell, line, bytes);
      if (r)
        memcpy(cell + half, output + column + half, bytes);
      else
        datamunge_nn_sinusoidal_row(c, half, base, cell + half);
    }
  }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_relative_bias_buckets(
    int64_t  heads,
    int64_t  queries,
    int64_t  keys,
    int64_t  radius,
    int64_t* buckets) {
  if (heads < 1 || queries < 1 || keys < 1 || radius < 0 || !buckets)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "clipped_relative_position_bias: invalid dimensions");
  int64_t pairs;
  if (radius > (INT64_MAX - 1) / 2 || !conv_mul_i64(queries, keys, &pairs) ||
      pairs > INT64_MAX / heads || 2 * radius + 1 > INT64_MAX / heads ||
      (uint64_t)pairs > SIZE_MAX / sizeof(int64_t))
    return datamunge_error(
        DATAMUNGE_LENGTH_ERROR, "clipped_relative_position_bias: tensor size overflow");
  *buckets = 2 * radius + 1;
  return DATAMUNGE_OK;
}

datamunge_status
datamunge_nn_relative_bias_lookup(int64_t queries, int64_t keys, int64_t radius, int64_t* output) {
  int64_t buckets;
  DATAMUNGE_TRY(datamunge_nn_relative_bias_buckets(1, queries, keys, radius, &buckets));
  if (!output)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "clipped_relative_position_bias: missing bucket buffer");
  for (int64_t q = 0; q < queries; ++q)
    for (int64_t k = 0; k < keys; ++k) {
      const int64_t delta   = k - q;
      const int64_t clamped = delta < -radius ? -radius : delta > radius ? radius : delta;
      output[q * keys + k]  = clamped + radius;
    }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_rotary_formula(PositionalApply apply, void* user) {
  DATAMUNGE_TRY(apply(user, 4, POS_MUL, 0, 2, 0));
  DATAMUNGE_TRY(apply(user, 5, POS_MUL, 1, 3, 0));
  DATAMUNGE_TRY(apply(user, 4, POS_MINUS, 4, 5, 0));
  DATAMUNGE_TRY(apply(user, 5, POS_MUL, 0, 3, 0));
  DATAMUNGE_TRY(apply(user, 6, POS_MUL, 1, 2, 0));
  DATAMUNGE_TRY(apply(user, 5, POS_PLUS, 5, 6, 0));
  return apply(user, POS_RESULT, POS_STACK, 4, 5, 0);
}

datamunge_status datamunge_nn_gaussian_fourier_formula(
    datamunge_nn_ShapeSpan input,
    datamunge_nn_ShapeSpan basis,
    PositionalApply        apply,
    void*                  user) {
  if (input.rank != 2 || !input.dims || basis.rank != 2 || !basis.dims ||
      basis.dims[0] != input.dims[1])
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "gaussian_fourier_features: need x [N, D] and B [D, m]");
  DATAMUNGE_TRY(apply(user, 2, POS_MATMUL, 0, 1, 0));
  DATAMUNGE_TRY(apply(user, 2, POS_SCALE, 2, 0, 2.0 * positional_pi));
  DATAMUNGE_TRY(apply(user, 3, POS_COS, 2, 0, 0));
  DATAMUNGE_TRY(apply(user, 2, POS_SIN, 2, 0, 0));
  return apply(user, POS_RESULT, POS_CONCAT, 3, 2, 0);
}

datamunge_status datamunge_nn_fourier_check_octaves(int64_t octaves) {
  if (octaves < 1)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "fourier_features: num_frequencies must be >= 1");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_fourier_visit(
    datamunge_nn_ShapeSpan input,
    int64_t                octaves,
    bool                   include_input,
    FourierAppend          append,
    void*                  user) {
  DATAMUNGE_TRY(datamunge_nn_fourier_check_octaves(octaves));
  if (!input.rank || !input.dims)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "fourier_features: x must have a coordinate axis");
  int64_t columns;
  if (octaves > (INT64_MAX - include_input) / 2 ||
      !conv_mul_i64(input.dims[input.rank - 1], 2 * octaves + include_input, &columns))
    return datamunge_error(DATAMUNGE_OVERFLOW, "fourier_features: feature size overflow");
  if (include_input)
    DATAMUNGE_TRY(append(user, POS_COPY, 0));
  for (int64_t k = 0; k < octaves; ++k) {
    const double scale = k > INT_MAX ? INFINITY : ldexp(1.0, (int)k) * positional_pi;
    DATAMUNGE_TRY(append(user, POS_SCALE, scale));
    DATAMUNGE_TRY(append(user, POS_SIN, 0));
    DATAMUNGE_TRY(append(user, POS_COS, 0));
  }
  return DATAMUNGE_OK;
}
