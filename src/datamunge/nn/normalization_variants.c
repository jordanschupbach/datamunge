/** @file normalization_variants.c
 *  @brief Native normalization formula scheduling and rank validation. */

#include <datamunge/nn/normalization_variants.h>
#include <math.h>

/** @brief Schedule one operation without scalar or extent operands. */
static inline datamunge_status norm_variant_step(
    datamunge_nn_NormalizationApply apply,
    void*                           user,
    datamunge_nn_NormalizationOp    op,
    size_t                          dst,
    size_t                          a,
    size_t                          b) {
  return apply(user, &(datamunge_nn_NormalizationStep){op, dst, a, b, 0, 0});
}

/** @brief Validate the functional normalization epsilon. */
static datamunge_status norm_variant_epsilon(double epsilon) {
  return epsilon >= 0 ? DATAMUNGE_OK
                      : datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "normalize: eps must be >= 0");
}

/** @brief Schedule functional and weight normalization with their original reductions. */
static datamunge_status standardize(
    datamunge_nn_NormalizationApply apply,
    void*                           user,
    datamunge_nn_NormalizationOp    average,
    bool                            center,
    double                          epsilon) {
  size_t value = 0;
  if (center) {
    DATAMUNGE_TRY(norm_variant_step(apply, user, average, 2, 0, 0));
    DATAMUNGE_TRY(norm_variant_step(apply, user, DATAMUNGE_NN_NV_SQUARED_DIFF, 3, 0, 2));
  } else {
    DATAMUNGE_TRY(norm_variant_step(apply, user, DATAMUNGE_NN_NV_MUL, 3, 0, 0));
  }
  DATAMUNGE_TRY(norm_variant_step(apply, user, average, 3, 3, 0));
  DATAMUNGE_TRY(apply(
      user, &(datamunge_nn_NormalizationStep){DATAMUNGE_NN_NV_ADD_SCALAR, 3, 3, 0, epsilon, 0}));
  DATAMUNGE_TRY(norm_variant_step(apply, user, DATAMUNGE_NN_NV_RSQRT, 3, 3, 0));
  if (center) {
    DATAMUNGE_TRY(norm_variant_step(apply, user, DATAMUNGE_NN_NV_SUB, 2, 0, 2));
    value = 2;
  }
  return norm_variant_step(apply, user, DATAMUNGE_NN_NV_MUL, DATAMUNGE_NN_NV_RESULT, value, 3);
}

/** @brief Build the analytic layer-normalization or RMS-normalization Jacobian. */
static datamunge_status norm_jacobian(
    datamunge_nn_NormalizationApply apply,
    void*                           user,
    int64_t                         dim,
    bool                            center,
    double                          epsilon) {
  DATAMUNGE_TRY(norm_variant_step(apply, user, DATAMUNGE_NN_NV_FLOAT, 0, 0, 0));
  size_t value = 0;
  if (center) {
    DATAMUNGE_TRY(norm_variant_step(apply, user, DATAMUNGE_NN_NV_MEAN_ALL, 2, 0, 0));
    DATAMUNGE_TRY(norm_variant_step(apply, user, DATAMUNGE_NN_NV_SUB, 2, 0, 2));
    value = 2;
  }
  DATAMUNGE_TRY(norm_variant_step(apply, user, DATAMUNGE_NN_NV_MUL, 3, value, value));
  DATAMUNGE_TRY(norm_variant_step(apply, user, DATAMUNGE_NN_NV_MEAN_ALL, 3, 3, 0));
  DATAMUNGE_TRY(apply(
      user, &(datamunge_nn_NormalizationStep){DATAMUNGE_NN_NV_ADD_SCALAR, 3, 3, 0, epsilon, 0}));
  DATAMUNGE_TRY(norm_variant_step(apply, user, DATAMUNGE_NN_NV_SQRT, 3, 3, 0));
  DATAMUNGE_TRY(norm_variant_step(apply, user, DATAMUNGE_NN_NV_DIV, 2, value, 3));
  const double d = (double)dim;
  if (center) {
    DATAMUNGE_TRY(
        apply(user, &(datamunge_nn_NormalizationStep){DATAMUNGE_NN_NV_ONES, 5, 0, 0, 0, dim}));
  }
  DATAMUNGE_TRY(
      apply(user, &(datamunge_nn_NormalizationStep){DATAMUNGE_NN_NV_EYE, 4, 0, 0, 0, dim}));
  if (center) {
    DATAMUNGE_TRY(norm_variant_step(apply, user, DATAMUNGE_NN_NV_OUTER, 5, 5, 5));
    DATAMUNGE_TRY(
        apply(user, &(datamunge_nn_NormalizationStep){DATAMUNGE_NN_NV_DIV_SCALAR, 5, 5, 0, d, 0}));
    DATAMUNGE_TRY(norm_variant_step(apply, user, DATAMUNGE_NN_NV_SUB, 4, 4, 5));
  }
  DATAMUNGE_TRY(norm_variant_step(apply, user, DATAMUNGE_NN_NV_OUTER, 2, 2, 2));
  DATAMUNGE_TRY(
      apply(user, &(datamunge_nn_NormalizationStep){DATAMUNGE_NN_NV_DIV_SCALAR, 2, 2, 0, d, 0}));
  DATAMUNGE_TRY(norm_variant_step(apply, user, DATAMUNGE_NN_NV_SUB, 4, 4, 2));
  return norm_variant_step(apply, user, DATAMUNGE_NN_NV_DIV, DATAMUNGE_NN_NV_RESULT, 4, 3);
}

/** @brief Schedule ScaleNorm with the usual gain initialization. */
static datamunge_status
norm_scale(datamunge_nn_NormalizationApply apply, void* user, int64_t features, double epsilon) {
  DATAMUNGE_TRY(apply(
      user,
      &(datamunge_nn_NormalizationStep){DATAMUNGE_NN_NV_GAIN, 2, 0, 0, sqrt((double)features), 1}));
  DATAMUNGE_TRY(norm_variant_step(apply, user, DATAMUNGE_NN_NV_MUL, 3, 0, 0));
  DATAMUNGE_TRY(norm_variant_step(apply, user, DATAMUNGE_NN_NV_SUM_LAST, 3, 3, 0));
  DATAMUNGE_TRY(apply(
      user, &(datamunge_nn_NormalizationStep){DATAMUNGE_NN_NV_ADD_SCALAR, 3, 3, 0, epsilon, 0}));
  DATAMUNGE_TRY(norm_variant_step(apply, user, DATAMUNGE_NN_NV_RSQRT, 3, 3, 0));
  DATAMUNGE_TRY(norm_variant_step(apply, user, DATAMUNGE_NN_NV_MUL, 3, 0, 3));
  return norm_variant_step(apply, user, DATAMUNGE_NN_NV_MUL, DATAMUNGE_NN_NV_RESULT, 3, 2);
}

/** @brief Schedule Dynamic Tanh with its three independently retained parameters. */
static datamunge_status norm_dynamic_tanh(
    datamunge_nn_NormalizationApply apply,
    void*                           user,
    int64_t                         features,
    double                          initial_alpha) {
  DATAMUNGE_TRY(apply(
      user, &(datamunge_nn_NormalizationStep){DATAMUNGE_NN_NV_ALPHA, 2, 0, 0, initial_alpha, 1}));
  DATAMUNGE_TRY(
      apply(user, &(datamunge_nn_NormalizationStep){DATAMUNGE_NN_NV_GAMMA, 3, 0, 0, 0, features}));
  DATAMUNGE_TRY(
      apply(user, &(datamunge_nn_NormalizationStep){DATAMUNGE_NN_NV_BETA, 4, 0, 0, 0, features}));
  DATAMUNGE_TRY(norm_variant_step(apply, user, DATAMUNGE_NN_NV_MUL, 2, 0, 2));
  DATAMUNGE_TRY(norm_variant_step(apply, user, DATAMUNGE_NN_NV_TANH, 2, 2, 0));
  DATAMUNGE_TRY(norm_variant_step(apply, user, DATAMUNGE_NN_NV_MUL, 2, 2, 3));
  return norm_variant_step(apply, user, DATAMUNGE_NN_NV_ADD, DATAMUNGE_NN_NV_RESULT, 2, 4);
}

datamunge_status datamunge_nn_normalization_formula(
    datamunge_nn_NormalizationVariant kind,
    datamunge_nn_ShapeSpan            input,
    size_t                            axis_count,
    bool                              center,
    double                            number,
    datamunge_nn_NormalizationApply   apply,
    void*                             user) {
  if (!apply || (input.rank && !input.dims))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "normalization: missing callback or shape");
  switch (kind) {
    case DATAMUNGE_NN_NORMALIZE:
      if (!axis_count)
        return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "normalize: axes must not be empty");
      DATAMUNGE_TRY(norm_variant_epsilon(number));
      return standardize(apply, user, DATAMUNGE_NN_NV_MEAN, center, number);
    case DATAMUNGE_NN_WEIGHT_STANDARDIZE:
      if (input.rank < 2)
        return datamunge_error(
            DATAMUNGE_INVALID_ARGUMENT, "weight_standardize: w must have rank >= 2");
      DATAMUNGE_TRY(norm_variant_epsilon(number));
      return standardize(apply, user, DATAMUNGE_NN_NV_MEAN_LEADING, true, number);
    case DATAMUNGE_NN_LAYER_JACOBIAN:
    case DATAMUNGE_NN_RMS_JACOBIAN: {
      const bool centered = kind == DATAMUNGE_NN_LAYER_JACOBIAN;
      if (input.rank != 1 || input.dims[0] < 1)
        return datamunge_error(
            DATAMUNGE_INVALID_ARGUMENT,
            "%s: x must be a non-empty vector",
            centered ? "layer_norm_jacobian" : "rms_norm_jacobian");
      return norm_jacobian(apply, user, input.dims[0], centered, number);
    }
    case DATAMUNGE_NN_SCALE_NORM:
    case DATAMUNGE_NN_DYNAMIC_TANH: {
      const bool scale = kind == DATAMUNGE_NN_SCALE_NORM;
      if (!input.rank)
        return datamunge_error(
            DATAMUNGE_INVALID_ARGUMENT,
            "%s: x must have at least one axis",
            scale ? "scale_norm" : "dynamic_tanh");
      const int64_t features = input.dims[input.rank - 1];
      if (features < 0)
        return datamunge_error(
            DATAMUNGE_INVALID_ARGUMENT, "normalization: negative feature extent");
      return scale ? norm_scale(apply, user, features, number)
                   : norm_dynamic_tanh(apply, user, features, number);
    }
  }
  return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "normalization: unknown formula");
}

datamunge_status datamunge_nn_weight_standardize_axes(size_t rank, int64_t* axes) {
  if (rank < 2)
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "weight_standardize: w must have rank >= 2");
  if (!axes || rank - 1 > SIZE_MAX / sizeof(*axes))
    return datamunge_error(DATAMUNGE_INVALID_ARGUMENT, "weight_standardize: invalid axis buffer");
  for (size_t i = 0; i < rank - 1; ++i)
    axes[i] = (int64_t)i;
  return DATAMUNGE_OK;
}
