/** @file dropout_variants.h
 *  @brief Reproducible Gaussian, alpha, spatial, and drop-path dropout. C++: dropout_variants.hpp.
 */
#ifndef DATAMUNGE_NN_DROPOUT_VARIANTS_H
#define DATAMUNGE_NN_DROPOUT_VARIANTS_H

#include <datamunge/nn/elementwise.h>
#include <datamunge/nn/random.h>

DATAMUNGE_C_BEGIN

/** @brief Noise law and grouping for a dropout call. */
typedef enum datamunge_nn_DropoutVariant {
  DATAMUNGE_NN_GAUSSIAN_DROPOUT, /**< Independent multiplicative Gaussian noise. */
  DATAMUNGE_NN_ALPHA_DROPOUT,    /**< Independent SELU saturation and affine correction. */
  DATAMUNGE_NN_SPATIAL_DROPOUT,  /**< One Bernoulli draw per example and channel. */
  DATAMUNGE_NN_DROP_PATH         /**< One Bernoulli draw per example. */
} datamunge_nn_DropoutVariant;

/** @brief Input axes retained by the dropout mask. */
typedef enum datamunge_nn_DropoutSharing {
  DATAMUNGE_NN_DROPOUT_ALL_AXES,      /**< Same shape as the input. */
  DATAMUNGE_NN_DROPOUT_BATCH_CHANNEL, /**< Same batch and channel axes, singleton middle axes. */
  DATAMUNGE_NN_DROPOUT_BATCH          /**< Same batch axis, all other axes are singletons. */
} datamunge_nn_DropoutSharing;

/** @brief Operand slots of the ordered dropout expression. */
typedef enum datamunge_nn_DropoutOperand {
  DATAMUNGE_NN_DROPOUT_INPUT = 0, /**< Input tensor or scalar element. */
  DATAMUNGE_NN_DROPOUT_MASK  = 1, /**< Sampled noise or zero-one mask. */
  DATAMUNGE_NN_DROPOUT_FIRST_RESULT =
      2, /**< The first operation's output, then one slot per step. */
  DATAMUNGE_NN_DROPOUT_SCALAR =
      8 /**< First scalar coefficient slot, then one slot per coefficient. */
} datamunge_nn_DropoutOperand;

/** @brief One binary operation and its two operands.
 *
 *  Operation i writes to DATAMUNGE_NN_DROPOUT_FIRST_RESULT + i.
 *  The last operation's result is the output. Execute in order and cast
 *  each coefficient to the tensor's floating dtype before applying it. */
typedef struct datamunge_nn_DropoutStep {
  datamunge_nn_BinaryOp operation; /**< Addition, subtraction, multiplication, or division. */
  unsigned char         left;      /**< Left input, mask, previous result or coefficient slot. */
  unsigned char         right;     /**< Right input, mask, previous result or coefficient slot. */
} datamunge_nn_DropoutStep;

/** @brief Immutable mask parameters and expression for one call.
 *  Construct with datamunge_nn_dropout_plan(). Adapters may execute the steps
 *  with automatic differentiation, while native callers can use the packed entry point. */
typedef struct datamunge_nn_DropoutPlan {
  bool                            active;       /**< Whether to draw a mask and apply the steps. */
  datamunge_nn_DropoutSharing     sharing;      /**< Axes selecting independent draws. */
  datamunge_nn_RandomDistribution distribution; /**< Native random sampler. */
  double                          first;        /**< Gaussian mean or probability of a one. */
  double                          second;       /**< Gaussian standard deviation or zero. */
  const datamunge_nn_DropoutStep* steps;        /**< Borrowed static expression. */
  size_t                          size;         /**< Number of steps. */
  double                          scalars[4];   /**< Coefficients in recipe order. */
} datamunge_nn_DropoutPlan;

/** @brief True if the arguments are valid and the output must be the unchanged input.
 *  @param variant Dropout variant.
 *  @param rate Dropout rate.
 *  @param training Whether training is enabled.
 *  @param rank Input rank, or -1 for an undefined input.
 *  @return Whether validation and sampling can be bypassed. */
DATAMUNGE_C_INLINE bool datamunge_nn_dropout_bypassed(
    datamunge_nn_DropoutVariant variant,
    double                      rate,
    bool                        training,
    int64_t                     rank) {
  if ((training && rate != 0) || !(rate >= 0 && rate < 1))
    return false;
  switch (variant) {
    case DATAMUNGE_NN_GAUSSIAN_DROPOUT:
    case DATAMUNGE_NN_ALPHA_DROPOUT:
      return true;
    case DATAMUNGE_NN_SPATIAL_DROPOUT:
      return rank >= 2;
    case DATAMUNGE_NN_DROP_PATH:
      return rank >= 1;
  }
  return false;
}

/** @brief Resolve validation, training bypass, mask distribution and arithmetic.
 *  @param variant Dropout variant.
 *  @param rate Probability in [0, 1).
 *  @param training Whether to apply noise. A valid rate of zero is also an identity.
 *  @param rank Input rank, or -1 for an undefined input.
 *  @param out Receives the plan.
 *  @return DATAMUNGE_OK or an argument or undefined-input error. */
DATAMUNGE_C_API datamunge_status datamunge_nn_dropout_plan(
    datamunge_nn_DropoutVariant variant,
    double                      rate,
    bool                        training,
    int64_t                     rank,
    datamunge_nn_DropoutPlan*   out);

/** @brief Resolve the shape of the broadcast noise or mask.
 *  @param plan Successful plan for this shape's rank.
 *  @param shape Input axis lengths.
 *  @param rank Number of axis lengths.
 *  @param out Receives rank axis lengths. May alias shape exactly.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT. */
DATAMUNGE_C_API datamunge_status datamunge_nn_dropout_mask_shape(
    const datamunge_nn_DropoutPlan* plan,
    const int64_t*                  shape,
    size_t                          rank,
    int64_t*                        out);

/** @brief Apply dropout to an aligned packed Float32 or Float64 host tensor.
 *
 *  The generator advances in row-major mask order. Inactive calls copy the
 *  input and leave the generator untouched. Shared variants still draw their
 *  mask if an intervening broadcast axis is empty.
 *  @param variant Dropout variant.
 *  @param generator Seeded state, required for active calls.
 *  @param rate Probability in [0, 1).
 *  @param training Whether to sample and apply noise.
 *  @param input Packed input with the stated shape.
 *  @param dtype Float32 or Float64.
 *  @param shape Input axis lengths, or NULL for a scalar.
 *  @param rank Number of dimensions.
 *  @param output Packed destination with the input dtype and shape.
 *                It may alias input exactly, or be disjoint from it.
 *  @return DATAMUNGE_OK or an argument, extent, or allocation error.
 *  @par Example
 *  @code{.c}
 *  datamunge_nn_Generator gen;
 *  datamunge_nn_Generator_seed(&gen, 7);
 *  const double x[] = {1, 2, 3, 4};
 *  double y[4];
 *  datamunge_nn_dropout_forward(DATAMUNGE_NN_DROP_PATH, &gen, 0.25, true, x,
 *      DATAMUNGE_NN_FLOAT64, (const int64_t[]){2, 2}, 2, y);
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_nn_dropout_forward(
    datamunge_nn_DropoutVariant variant,
    datamunge_nn_Generator*     generator,
    double                      rate,
    bool                        training,
    const void*                 input,
    int                         dtype,
    const int64_t*              shape,
    size_t                      rank,
    void*                       output);

DATAMUNGE_C_END
#endif
