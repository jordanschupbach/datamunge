/** @file pooling_variants.c
 *  @brief Pooling variant geometry, binomial coefficients and Tensor operation order. */

#include "conv_impl.h"

#include <math.h>
#include "pooling_variants_impl.h"

datamunge_status datamunge_nn_pooling_nhwc(size_t rank, const char* operation) {
  if (rank != 4)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: x must be [N, H, W, C]", operation);
  return DATAMUNGE_OK;
}

datamunge_status
datamunge_nn_pooling_positive(double value, const char* parameter, const char* operation) {
  if (!(value > 0))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: %s must be > 0", operation, parameter);
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_pooling_gem_scalar(int64_t elements) {
  if (elements != 1)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "gem_pool2d: p must be a scalar");
  return DATAMUNGE_OK;
}

/** @brief Validate an NHWC shape before using its spatial dimensions. */
static datamunge_status pool_variant_shape(datamunge_nn_ShapeSpan input, const char* operation) {
  DATAMUNGE_TRY(datamunge_nn_pooling_nhwc(input.rank, operation));
  if (!input.dims)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: missing shape dimensions", operation);
  for (size_t i = 0; i < input.rank; ++i)
    if (input.dims[i] < 0)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: negative input extent", operation);
  return DATAMUNGE_OK;
}

/** @brief Compute both padding amounts without overflowing intermediate extents. */
static bool pool_variant_padding(
    int64_t  input,
    int64_t  output,
    int64_t  window,
    int64_t  stride,
    int64_t* leading,
    int64_t* trailing) {
  int64_t last;
  if (!conv_mul_i64(output - 1, stride, &last))
    return false;
  int64_t slack;
  if (!conv_sub_i64(input, last, &slack) || slack < 0)
    return false;
  const int64_t pad = window > slack ? window - slack : 0;
  if (pad > INT64_MAX - input)
    return false;
  *leading  = pad / 2;
  *trailing = pad - *leading;
  return true;
}

datamunge_status datamunge_nn_logsumexp_pool_plan(
    datamunge_nn_ShapeSpan       input,
    int64_t                      window,
    int64_t                      stride,
    datamunge_nn_ConvPadding     padding,
    datamunge_nn_PoolWindowPlan* plan) {
  DATAMUNGE_TRY(pool_variant_shape(input, "logsumexp_pool2d"));
  if (window < 1 || stride < 1)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "logsumexp_pool2d: window and stride must be >= 1");
  if (padding != DATAMUNGE_NN_CONV_VALID && padding != DATAMUNGE_NN_CONV_SAME)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "logsumexp_pool2d: padding must be Valid or Same");
  if (!plan)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "logsumexp_pool2d: missing output plan");
  const int64_t         h = input.dims[1], w = input.dims[2];
  datamunge_nn_ConvAxis row, col;
  DATAMUNGE_TRY(datamunge_nn_conv_axis(h, window, stride, 1, padding, 0, 0, &row));
  DATAMUNGE_TRY(datamunge_nn_conv_axis(w, window, stride, 1, padding, 0, 0, &col));
  if (row.out < 1 || col.out < 1)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "logsumexp_pool2d: window larger than the input");
  datamunge_nn_PoolWindowPlan tmp = {.out_height = row.out, .out_width = col.out};
  int64_t                     taps;
  if (!conv_mul_i64(window, window, &taps) ||
      !pool_variant_padding(h, row.out, window, stride, &tmp.top, &tmp.bottom) ||
      !pool_variant_padding(w, col.out, window, stride, &tmp.left, &tmp.right))
    return datamunge_error(DATAMUNGE_OVERFLOW, "logsumexp_pool2d: window geometry overflow");
  *plan = tmp;
  return DATAMUNGE_OK;
}

/** @brief Running quotient and remainder of a scaled adaptive cell boundary. */
typedef struct PoolBoundary {
  int64_t position;  /**< Floor of the current boundary. */
  int64_t remainder; /**< Fractional numerator at the current boundary. */
  int64_t whole;     /**< Integer increment per cell. */
  int64_t fraction;  /**< Fractional numerator to add per cell. */
  int64_t cells;     /**< Fractional denominator and number of output cells. */
} PoolBoundary;

/** @brief Advance to the next boundary, returning its ceiling without multiplying extents. */
static inline int64_t pool_boundary_next(PoolBoundary* cursor) {
  cursor->position += cursor->whole;
  const int64_t until_carry = cursor->cells - cursor->remainder;
  if (cursor->fraction >= until_carry) {
    ++cursor->position;
    cursor->remainder = cursor->fraction - until_carry;
  } else {
    cursor->remainder += cursor->fraction;
  }
  return cursor->position + (cursor->remainder != 0);
}

datamunge_status datamunge_nn_adaptive_pool_visit(
    datamunge_nn_ShapeSpan        input,
    int64_t                       out_height,
    int64_t                       out_width,
    bool                          maximum,
    datamunge_nn_AdaptivePoolCell visit,
    void*                         user) {
  const char* name = maximum ? "adaptive_max_pool2d" : "adaptive_avg_pool2d";
  DATAMUNGE_TRY(pool_variant_shape(input, name));
  const int64_t h = input.dims[1], w = input.dims[2];
  if (out_height < 1 || out_height > h || out_width < 1 || out_width > w)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "%s: output size must be between 1 and the input size", name);
  if (!visit)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: missing cell visitor", name);
  PoolBoundary       row       = {0, 0, h / out_height, h % out_height, out_height};
  const PoolBoundary first_col = {0, 0, w / out_width, w % out_width, out_width};
  for (int64_t r = 0; r < out_height; ++r) {
    const int64_t h0 = row.position, h1 = pool_boundary_next(&row);
    PoolBoundary  col = first_col;
    for (int64_t c = 0; c < out_width; ++c) {
      const int64_t w0 = col.position, w1 = pool_boundary_next(&col);
      DATAMUNGE_TRY(visit(user, h0, h1, w0, w1, c == out_width - 1));
    }
  }
  return DATAMUNGE_OK;
}

/** @brief Validate the supported binomial row length. */
static datamunge_status blur_size(int64_t filter_size) {
  if (filter_size < 1 || filter_size > 7)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "blur_pool2d: filter_size must be in [1, 7]");
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_blur_pool_plan(
    datamunge_nn_ShapeSpan       input,
    int64_t                      stride,
    int64_t                      filter_size,
    datamunge_nn_PoolWindowPlan* plan,
    bool*                        reflect) {
  DATAMUNGE_TRY(pool_variant_shape(input, "blur_pool2d"));
  if (stride < 1)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "blur_pool2d: stride must be >= 1");
  DATAMUNGE_TRY(blur_size(filter_size));
  if (!plan || !reflect)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "blur_pool2d: missing output plan");
  const int64_t               h = input.dims[1], w = input.dims[2];
  datamunge_nn_PoolWindowPlan tmp = {
      .out_height = h ? 1 + (h - 1) / stride : 0, .out_width = w ? 1 + (w - 1) / stride : 0};
  if (!pool_variant_padding(h, tmp.out_height, filter_size, stride, &tmp.top, &tmp.bottom) ||
      !pool_variant_padding(w, tmp.out_width, filter_size, stride, &tmp.left, &tmp.right))
    return datamunge_error(DATAMUNGE_OVERFLOW, "blur_pool2d: window geometry overflow");
  *reflect = tmp.top < h && tmp.bottom < h && tmp.left < w && tmp.right < w;
  *plan    = tmp;
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_blur_pool_weights(int64_t size, int64_t channels, double* weights) {
  DATAMUNGE_TRY(blur_size(size));
  if (channels < 0 || (channels && !weights))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "blur_pool2d: invalid filter buffer");
  int64_t count;
  if (!conv_mul_i64(size * size, channels, &count) || (uint64_t)count > SIZE_MAX / sizeof(double))
    return datamunge_error(DATAMUNGE_OVERFLOW, "blur_pool2d: filter size overflow");
  double row[7] = {1.0};
  for (int64_t n = 1; n < size; ++n)
    for (int64_t i = n; i > 0; --i)
      row[i] += row[i - 1];
  double total = 0.0;
  for (int64_t i = 0; i < size; ++i)
    total += row[i];
  for (int64_t y = 0; y < size; ++y)
    for (int64_t x = 0; x < size; ++x) {
      const double value = row[y] * row[x] / (total * total);
      for (int64_t c = 0; c < channels; ++c)
        weights[(y * size + x) * channels + c] = value;
    }
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_pooling_log_taps(
    const datamunge_nn_PoolWindowPlan* plan,
    int64_t                            window,
    int64_t                            stride,
    PoolTap                            visit,
    void*                              user) {
  const int64_t height = (plan->out_height - 1) * stride + 1;
  const int64_t width  = (plan->out_width - 1) * stride + 1;
  for (int64_t y = 0; y < window; ++y)
    for (int64_t x = 0; x < window; ++x)
      DATAMUNGE_TRY(visit(user, y, y + height, x, x + width));
  return DATAMUNGE_OK;
}

datamunge_status datamunge_nn_pooling_power_formula(PoolApply apply, void* user, double exponent) {
  DATAMUNGE_TRY(apply(user, 3, POOL_ABS, 0, 0, 0));
  DATAMUNGE_TRY(apply(user, 4, POOL_POSITIVE, 3, 0, 0));
  if (exponent != 1.0) {
    DATAMUNGE_TRY(apply(user, 3, POOL_SAFE_ONE, 4, 3, 0));
    DATAMUNGE_TRY(apply(user, 3, POOL_POW_SCALAR, 3, 0, exponent));
    DATAMUNGE_TRY(apply(user, 3, POOL_SAFE_ZERO, 4, 3, 0));
  }
  DATAMUNGE_TRY(apply(user, 3, POOL_AVERAGE, 3, 0, 0));
  DATAMUNGE_TRY(apply(user, 4, POOL_POSITIVE, 3, 0, 0));
  DATAMUNGE_TRY(apply(user, 3, POOL_SAFE_ONE, 4, 3, 0));
  DATAMUNGE_TRY(apply(user, 3, POOL_POW_SCALAR, 3, 0, 1.0 / exponent));
  return apply(user, POOL_RESULT, POOL_SAFE_ZERO, 4, 3, 0);
}

datamunge_status datamunge_nn_pooling_gem_formula(
    PoolApply apply,
    void*     user,
    bool      learned,
    double    exponent,
    double    epsilon) {
  if (learned) {
    DATAMUNGE_TRY(apply(user, 1, POOL_SCALAR_VIEW, 1, 0, 0));
    DATAMUNGE_TRY(apply(user, 4, POOL_RECIPROCAL, 1, 0, 0));
  }
  DATAMUNGE_TRY(apply(user, 3, POOL_CLAMP, 0, 0, epsilon));
  DATAMUNGE_TRY(apply(user, 3, learned ? POOL_POW : POOL_POW_SCALAR, 3, 1, exponent));
  DATAMUNGE_TRY(apply(user, 3, POOL_MEAN_HW, 3, 0, 0));
  return apply(
      user,
      POOL_RESULT,
      learned ? POOL_POW : POOL_POW_SCALAR,
      3,
      4,
      learned ? 0.0 : 1.0 / exponent);
}

datamunge_status datamunge_nn_pooling_log_formula(PoolApply apply, void* user, double beta) {
  DATAMUNGE_TRY(apply(user, 3, POOL_LOG_TAPS, 0, 0, -INFINITY));
  DATAMUNGE_TRY(apply(user, 4, POOL_LOG_MAX, 3, 0, 0));
  DATAMUNGE_TRY(apply(user, 5, POOL_LOG_STACK, 0, 0, 0));
  DATAMUNGE_TRY(apply(user, 5, POOL_LOG_SUM, 5, 0, 0));
  DATAMUNGE_TRY(apply(user, 5, POOL_LOG_SHAPE, 5, 0, 0));
  DATAMUNGE_TRY(apply(user, 3, POOL_SUB, 3, 4, 0));
  DATAMUNGE_TRY(apply(user, 3, POOL_SCALE, 3, 0, beta));
  DATAMUNGE_TRY(apply(user, 3, POOL_EXP, 3, 0, 0));
  DATAMUNGE_TRY(apply(user, 3, POOL_LOG_SUM, 3, 0, 0));
  DATAMUNGE_TRY(apply(user, 3, POOL_DIV, 3, 5, 0));
  DATAMUNGE_TRY(apply(user, 3, POOL_LOG, 3, 0, 0));
  DATAMUNGE_TRY(apply(user, 3, POOL_DIV_SCALAR, 3, 0, beta));
  DATAMUNGE_TRY(apply(user, 4, POOL_LOG_SHAPE, 4, 0, 0));
  return apply(user, POOL_RESULT, POOL_ADD, 4, 3, 0);
}
