/** @file normalization_variants.h
 *  @brief Native normalization formulas over caller-supplied recorded Tensor operations. */
#ifndef DATAMUNGE_NN_NORMALIZATION_VARIANTS_H
#define DATAMUNGE_NN_NORMALIZATION_VARIANTS_H

#include <datamunge/nn/shape.h>

DATAMUNGE_C_BEGIN

/** @brief A normalization function or its analytic Jacobian. */
typedef enum datamunge_nn_NormalizationVariant {
  DATAMUNGE_NN_NORMALIZE,      /**< Functional normalization over given axes. */
  DATAMUNGE_NN_LAYER_JACOBIAN, /**< Jacobian of a centered normalization. */
  DATAMUNGE_NN_RMS_JACOBIAN,   /**< Jacobian of RMS normalization. */
  DATAMUNGE_NN_SCALE_NORM,     /**< Normalize using one learnable gain. */
  DATAMUNGE_NN_DYNAMIC_TANH,   /**< Apply learnable input scale, then tanh and affine parameters. */
  DATAMUNGE_NN_WEIGHT_STANDARDIZE /**< Normalize over all axes before the last. */
} datamunge_nn_NormalizationVariant;

/** @brief One Tensor operation requested by the native normalization formula. */
typedef enum datamunge_nn_NormalizationOp {
  DATAMUNGE_NN_NV_FLOAT,        /**< Convert a to its corresponding floating dtype. */
  DATAMUNGE_NN_NV_MEAN,         /**< Mean over the caller's axes, retaining dimensions. */
  DATAMUNGE_NN_NV_MEAN_ALL,     /**< Mean over all elements. */
  DATAMUNGE_NN_NV_MEAN_LEADING, /**< Mean over axes before the last, retaining dimensions. */
  DATAMUNGE_NN_NV_SUM_LAST,     /**< Sum over the last axis, retaining dimensions. */
  DATAMUNGE_NN_NV_SQUARED_DIFF, /**< Squared difference between a and b. */
  DATAMUNGE_NN_NV_ADD_SCALAR,   /**< Add number to a. */
  DATAMUNGE_NN_NV_ADD,          /**< Add a and b. */
  DATAMUNGE_NN_NV_SUB,          /**< Subtract b from a. */
  DATAMUNGE_NN_NV_MUL,          /**< Multiply a and b. */
  DATAMUNGE_NN_NV_DIV,          /**< Divide a by b. */
  DATAMUNGE_NN_NV_DIV_SCALAR,   /**< Divide a by number. */
  DATAMUNGE_NN_NV_SQRT,         /**< Square root of a. */
  DATAMUNGE_NN_NV_RSQRT,        /**< Inverse square root of a. */
  DATAMUNGE_NN_NV_TANH,         /**< Hyperbolic tangent of a. */
  DATAMUNGE_NN_NV_OUTER,        /**< Outer product of the vectors a and b. */
  DATAMUNGE_NN_NV_EYE,          /**< Identity matrix of order extent in a's dtype. */
  DATAMUNGE_NN_NV_ONES,         /**< Vector of extent ones in a's dtype. */
  DATAMUNGE_NN_NV_GAIN,         /**< Fetch parameter g, initialized to number. */
  DATAMUNGE_NN_NV_ALPHA,        /**< Fetch parameter alpha, initialized to number. */
  DATAMUNGE_NN_NV_GAMMA,        /**< Fetch a gain vector initialized to ones. */
  DATAMUNGE_NN_NV_BETA          /**< Fetch an offset vector initialized to zeros. */
} datamunge_nn_NormalizationOp;

/** @brief A primitive step with operand slots and optional literals. */
typedef struct datamunge_nn_NormalizationStep {
  datamunge_nn_NormalizationOp op;     /**< Primitive to evaluate. */
  size_t                       dst;    /**< Destination slot, which may match an input slot. */
  size_t                       a;      /**< First input slot if used by the operation. */
  size_t                       b;      /**< Second input slot if used by the operation. */
  double                       number; /**< Optional scalar operand or initializer. */
  int64_t                      extent; /**< Vector length or matrix order, when applicable. */
} datamunge_nn_NormalizationStep;

/** @brief Slots occupied by a native normalization program. */
enum {
  DATAMUNGE_NN_NV_INPUT  = 0, /**< Initial input slot. */
  DATAMUNGE_NN_NV_RESULT = 1, /**< Completed result slot. */
  DATAMUNGE_NN_NV_SLOTS  = 6  /**< Number of required slots. */
};

/** @brief Synchronous evaluator for a single recorded Tensor operation.
 *  @param user Borrowed evaluator context.
 *  @param step Borrowed for this call. Read the input slots before replacing the destination.
 *  @return DATAMUNGE_OK or a backend error, which stops the formula.
 */
typedef datamunge_status (
    *datamunge_nn_NormalizationApply)(void* user, const datamunge_nn_NormalizationStep* step);

/** @brief Evaluate a normalization formula using an existing Tensor backend.
 *
 *  The backend owns the slots, supplies selected axes for functional
 *  normalization, and records or differentiates its primitives as needed.
 *  @param kind Formula to evaluate.
 *  @param input Input shape, used by all formulas except functional normalization.
 *  @param axis_count Number of selected axes for DATAMUNGE_NN_NORMALIZE.
 *  @param center Center the input for DATAMUNGE_NN_NORMALIZE.
 *  @param number Alpha initialization for Dynamic Tanh, epsilon otherwise.
 *  @param apply Primitive evaluator, called synchronously.
 *  @param user Borrowed evaluator context.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, or the first backend error.
 *  @par Example
 *  @code{.c}
 *  #include <math.h>
 *
 *  static datamunge_status scalar_rms(void* user, const datamunge_nn_NormalizationStep* op) {
 *    double* slot = user;
 *    const double a = slot[op->a];
 *    switch (op->op) {
 *      case DATAMUNGE_NN_NV_MUL: slot[op->dst] = a * slot[op->b]; break;
 *      case DATAMUNGE_NN_NV_MEAN: slot[op->dst] = a; break;
 *      case DATAMUNGE_NN_NV_ADD_SCALAR: slot[op->dst] = a + op->number; break;
 *      case DATAMUNGE_NN_NV_RSQRT: slot[op->dst] = 1 / sqrt(a); break;
 *      default: return DATAMUNGE_INVALID_ARGUMENT;
 *    }
 *    return DATAMUNGE_OK;
 *  }
 *
 *  static void run_example(void) {
 *    double slot[DATAMUNGE_NN_NV_SLOTS] = {-3.0};
 *    datamunge_nn_normalization_formula(DATAMUNGE_NN_NORMALIZE,
 *        (datamunge_nn_ShapeSpan){NULL, 0}, 1, false, 7.0, scalar_rms, slot);
 *    // slot[DATAMUNGE_NN_NV_RESULT] is -0.75.
 *  }
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_nn_normalization_formula(
    datamunge_nn_NormalizationVariant kind,
    datamunge_nn_ShapeSpan            input,
    size_t                            axis_count,
    bool                              center,
    double                            number,
    datamunge_nn_NormalizationApply   apply,
    void*                             user);

/** @brief Write the axes that Weight Standardization reduces over.
 *  @param rank Tensor rank, at least two.
 *  @param axes Destination for rank minus one axis indices.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT.
 *  @par Example
 *  @code{.c}
 *  int64_t axes[3];
 *  datamunge_nn_weight_standardize_axes(4, axes);
 *  // axes is {0, 1, 2}.
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_nn_weight_standardize_axes(size_t rank, int64_t* axes);

DATAMUNGE_C_END
#endif
