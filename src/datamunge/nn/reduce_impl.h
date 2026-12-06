/** @file reduce_impl.h
 *  @brief Axis validation and tensor formulas shared by C and C++ reductions.
 *
 *  Include after defining the translation unit's reduction primitives. */

/** @brief Compare signed axis indices without overflowing. */
static inline int datamunge_nn_reduce_compare_axes(const void* lhs, const void* rhs) {
  const int64_t a = *(const int64_t*)lhs, b = *(const int64_t*)rhs;
  return (a > b) - (a < b);
}

/** @brief Normalize reduction axes after validating the buffers. */
static inline datamunge_status datamunge_nn_reduce_axes_inline(
    size_t         rank,
    const int64_t* axes,
    size_t         count,
    const char*    operation,
    int64_t*       out) {
  if (!count) {
    for (size_t i = 0; i < rank; ++i)
      out[i] = (int64_t)i;
    return DATAMUNGE_OK;
  }
  for (size_t i = 0; i < count; ++i) {
    size_t normalized = 0;
    DATAMUNGE_TRY(datamunge_nn_shape_axis_inline(axes[i], rank, operation, &normalized));
    out[i] = (int64_t)normalized;
  }
  if (count > 1)
    qsort(out, count, sizeof(*out), datamunge_nn_reduce_compare_axes);
  for (size_t i = 1; i < count; ++i)
    if (out[i - 1] == out[i])
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: repeated axis", operation);
  return DATAMUNGE_OK;
}

/** @brief Check the requested axes and count elements after validating buffers. */
static inline datamunge_status datamunge_nn_reduce_elements_inline(
    const int64_t* shape,
    size_t         rank,
    const int64_t* axes,
    size_t         count,
    const char*    operation,
    int64_t*       out) {
  bool empty = false;
  for (size_t i = 0; i < count; ++i) {
    if (axes[i] < 0 || (uint64_t)axes[i] >= rank || shape[axes[i]] < 0)
      return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "reduction: invalid axis or extent");
    empty = empty || !shape[axes[i]];
  }
  if (empty && operation)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "%s: empty axis", operation);
  int64_t elements = 1;
  if (empty)
    elements = 0;
  else
    for (size_t i = 0; i < count; ++i) {
      const int64_t extent = shape[axes[i]];
      if ((elements | extent) > INT32_MAX && elements > INT64_MAX / extent)
        return datamunge_error(DATAMUNGE_OVERFLOW, "tensor element count overflow");
      elements *= extent;
    }
  *out = elements;
  return DATAMUNGE_OK;
}

/** @brief Form the floating mean using the already validated reduction count. */
static inline ReduceValue
reduce_mean(ReduceContext* ctx, ReduceOperand input, bool keepdims, int64_t count) {
  const ReduceValue floating = reduce_float(ctx, input);
  return reduce_count_div(ctx, reduce_mean_sum(ctx, floating, keepdims), count);
}

/** @brief Compute the population variance and optionally its square root. */
static inline ReduceValue
reduce_variance(ReduceContext* ctx, ReduceOperand input, bool keepdims, bool standard_deviation) {
  const ReduceValue floating = reduce_float(ctx, input);
  const ReduceValue center   = reduce_average(ctx, floating, true);
  const ReduceValue variance =
      reduce_average(ctx, reduce_square(ctx, reduce_sub(ctx, floating, center)), keepdims);
  return standard_deviation ? reduce_sqrt(ctx, variance) : variance;
}

/** @brief Compute the Euclidean norm over the selected dimensions. */
static inline ReduceValue reduce_norm(ReduceContext* ctx, ReduceOperand input, bool keepdims) {
  return reduce_sqrt(ctx, reduce_sum(ctx, reduce_square(ctx, reduce_float(ctx, input)), keepdims));
}

/** @brief Compute logsumexp using a detached finite shift. */
static inline ReduceValue reduce_logsumexp(ReduceContext* ctx, ReduceOperand input, bool keepdims) {
  const ReduceValue floating = reduce_float(ctx, input);
  const ReduceValue shift    = reduce_finite_max(ctx, floating);
  const ReduceValue result   = reduce_add(
      ctx,
      reduce_log(ctx, reduce_sum(ctx, reduce_exp(ctx, reduce_sub(ctx, floating, shift)), true)),
      shift);
  return keepdims ? result : reduce_squeeze(ctx, result);
}

/** @brief Normalize a strided tensor with the usual broadcast and reduction primitives. */
static inline ReduceValue
reduce_normalize(ReduceContext* ctx, ReduceOperand input, bool logarithmic) {
  const ReduceValue source = reduce_detach(ctx, input);
  if (logarithmic) {
    const ReduceValue shifted = reduce_sub(ctx, source, reduce_max(ctx, source));
    return reduce_sub(
        ctx, shifted, reduce_log(ctx, reduce_sum(ctx, reduce_exp(ctx, shifted), true)));
  }
  const ReduceValue exps = reduce_exp(ctx, reduce_sub(ctx, source, reduce_max(ctx, source)));
  return reduce_div(ctx, exps, reduce_sum(ctx, exps, true));
}

/** @brief Differentiate exponential normalization, retaining the higher-order graph. */
static inline ReduceValue reduce_normalization_vjp(
    ReduceContext* ctx,
    ReduceOperand  gradient,
    ReduceOperand  output,
    bool           logarithmic) {
  if (logarithmic) {
    const ReduceValue total       = reduce_sum(ctx, gradient, true);
    const ReduceValue probability = reduce_exp(ctx, output);
    return reduce_sub(ctx, gradient, reduce_mul(ctx, probability, total));
  }
  const ReduceValue dot = reduce_sum(ctx, reduce_mul(ctx, gradient, output), true);
  return reduce_mul(ctx, output, reduce_sub(ctx, gradient, dot));
}
