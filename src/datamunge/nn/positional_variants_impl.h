/** @file positional_variants_impl.h
 *  @brief Differentiable positional formulas shared with the Tensor adapter. */
#ifndef DATAMUNGE_NN_POSITIONAL_VARIANTS_IMPL_H
#define DATAMUNGE_NN_POSITIONAL_VARIANTS_IMPL_H

#include <datamunge/nn/positional_variants.h>
#include <math.h>

DATAMUNGE_C_BEGIN

/** @brief Write one interleaved sinusoidal row for a validated even feature width. */
static inline void
datamunge_nn_sinusoidal_row(int64_t position, int64_t width, double base, double* output) {
  for (int64_t pair = 0; pair < width / 2; ++pair) {
    const double theta  = (double)position / pow(base, 2.0 * (double)pair / (double)width);
    output[2 * pair]     = sin(theta);
    output[2 * pair + 1] = cos(theta);
  }
}

/** @brief Validate and prepare the inverse frequencies without crossing a call boundary. */
static inline datamunge_status datamunge_nn_rope_plan_inline(
    int64_t                width,
    double                 base,
    int                    scaling,
    double                 factor,
    datamunge_nn_RopePlan* plan) {
  if (width < 2 || width % 2 != 0)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "rope_inverse_frequencies: d must be even and >= 2");
  if (!(base > 0))
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "rope_inverse_frequencies: base must be > 0");
  if (scaling != DATAMUNGE_NN_ROPE_NONE && !(factor >= 1))
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "rope_inverse_frequencies: factor must be >= 1");
  if (scaling == DATAMUNGE_NN_ROPE_NTK && width < 4)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "rope_inverse_frequencies: NTK scaling needs d >= 4");
  if (!plan)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "rope_inverse_frequencies: missing output plan");
  if ((uint64_t)(width / 2) > SIZE_MAX / sizeof(double))
    return datamunge_error(DATAMUNGE_OVERFLOW, "rope_inverse_frequencies: table size overflow");
  if (scaling == DATAMUNGE_NN_ROPE_NTK)
    base *= pow(factor, (double)width / (double)(width - 2));
  *plan = (datamunge_nn_RopePlan){
      width / 2, base, scaling == DATAMUNGE_NN_ROPE_POSITION_INTERPOLATION ? factor : 1.0};
  return DATAMUNGE_OK;
}

/** @brief Fill a validated rotary plan's double frequency buffer in pair order. */
static inline void datamunge_nn_rope_frequencies_inline(
    const datamunge_nn_RopePlan* plan,
    double*                      output) {
  const double width = (double)(2 * plan->count);
  if (plan->divisor == 1.0) {
    for (int64_t j = 0; j < plan->count; ++j)
      output[j] = pow(plan->base, -2.0 * (double)j / width);
  } else {
    for (int64_t j = 0; j < plan->count; ++j)
      output[j] = pow(plan->base, -2.0 * (double)j / width) / plan->divisor;
  }
}

/** @brief Primitive of the recorded rotary or Gaussian Fourier formula. */
typedef enum PositionalOp {
  POS_COPY,   /**< Append the unscaled input coordinates. */
  POS_MUL,    /**< Multiply a and b elementwise. */
  POS_PLUS,   /**< Add a and b. */
  POS_MINUS,  /**< Subtract b from a. */
  POS_STACK,  /**< Stack the two positions of each rotary pair. */
  POS_MATMUL, /**< Convert operands to the input's floating dtype and multiply. */
  POS_SCALE,  /**< Multiply a by a scalar. */
  POS_SIN,    /**< Sine of a. */
  POS_COS,    /**< Cosine of a. */
  POS_CONCAT  /**< Concatenate the two Gaussian feature blocks. */
} PositionalOp;

/** @brief Indices in the recorded formula's workspace. */
enum {
  POS_RESULT = 4, /**< Completed Tensor result. */
  POS_SLOTS  = 7  /**< Input, result and temporary slots. */
};

/** @brief Record one Tensor primitive and store its result in the requested slot. */
typedef datamunge_status (
    *PositionalApply)(void* user, size_t dest, PositionalOp op, size_t a, size_t b, double scale);

/** @brief Rotate pairs using value slots zero and one and angle slots two and three. */
datamunge_status datamunge_nn_rotary_formula(PositionalApply apply, void* user);

/** @brief Validate both Gaussian feature matrices and record their projection and features. */
datamunge_status datamunge_nn_gaussian_fourier_formula(
    datamunge_nn_ShapeSpan input,
    datamunge_nn_ShapeSpan basis,
    PositionalApply        apply,
    void*                  user);

/** @brief Append one block of a Fourier encoding to the graph. */
typedef datamunge_status (*FourierAppend)(void* user, PositionalOp op, double scale);

/** @brief Visit the original coordinates and octave feature blocks in order. */
datamunge_status datamunge_nn_fourier_visit(
    datamunge_nn_ShapeSpan input,
    int64_t                octaves,
    bool                   include_input,
    FourierAppend          append,
    void*                  user);

/** @brief Validate the octave count before reading the Tensor's shape. */
datamunge_status datamunge_nn_fourier_check_octaves(int64_t octaves);

DATAMUNGE_C_END
#endif
