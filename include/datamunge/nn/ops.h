/** @file ops.h
 *  @brief Execute tensor formulas with backend-provided primitives. */
#ifndef DATAMUNGE_NN_OPS_H
#define DATAMUNGE_NN_OPS_H

#include <datamunge/nn/dtype.h>
#include <datamunge/nn/shape.h>

DATAMUNGE_C_BEGIN

/** @brief Metadata for one tensor operand. */
typedef struct datamunge_nn_FormulaLayout {
  datamunge_nn_ShapeSpan shape; /**< Logical dimensions. */
  int                    dtype; /**< Element type code, or -1 for an undefined tensor. */
} datamunge_nn_FormulaLayout;

/** @brief Workspace layout shared by tensor formulas. */
enum {
  DATAMUNGE_NN_FORMULA_RESULT, /**< Result slot, initially empty. */
  DATAMUNGE_NN_FORMULA_TEMP,   /**< First scratch slot. */
  DATAMUNGE_NN_FORMULA_AUX,    /**< Second scratch slot. */
  DATAMUNGE_NN_FORMULA_INPUT   /**< First borrowed input slot, followed by later inputs. */
};

/** @brief Primitive requested by a tensor formula. */
typedef enum datamunge_nn_FormulaOp {
  DATAMUNGE_NN_FORMULA_ADD,           /**< Elementwise addition with broadcasting. */
  DATAMUNGE_NN_FORMULA_SUBTRACT,      /**< Subtract the second tensor from the first. */
  DATAMUNGE_NN_FORMULA_SUB_SCALAR,    /**< Subtract the scalar from the first tensor. */
  DATAMUNGE_NN_FORMULA_SCALE_LEFT,    /**< Multiply with the scalar as the left operand. */
  DATAMUNGE_NN_FORMULA_SCALE_RIGHT,   /**< Multiply with the scalar as the right operand. */
  DATAMUNGE_NN_FORMULA_MATMUL,        /**< Matrix multiplication without transposition. */
  DATAMUNGE_NN_FORMULA_SQUARE,        /**< Square each element. */
  DATAMUNGE_NN_FORMULA_SUM_LAST_KEEP, /**< Sum over the last axis, retaining the dimension. */
  DATAMUNGE_NN_FORMULA_CLIP_UNIT,     /**< Clip each element to [0, 1]. */
  DATAMUNGE_NN_FORMULA_ZEROS_LIKE,  /**< Allocate zeros in the shape, dtype and device of the first
                                       tensor. */
  DATAMUNGE_NN_FORMULA_FULL_LIKE,   /**< Allocate a scalar-filled copy of the first tensor's layout.
                                     */
  DATAMUNGE_NN_FORMULA_MATMUL_NT,   /**< Matrix multiplication with the right matrix transposed. */
  DATAMUNGE_NN_FORMULA_TANH,        /**< Apply hyperbolic tangent elementwise. */
  DATAMUNGE_NN_FORMULA_EXPAND_LAST, /**< Append a singleton axis. */
  DATAMUNGE_NN_FORMULA_MULTIPLY,    /**< Elementwise multiplication with broadcasting. */
  DATAMUNGE_NN_FORMULA_SOFTPLUS,    /**< Elementwise softplus. */
  DATAMUNGE_NN_FORMULA_MAXIMUM, /**< Elementwise maximum, with ties going to the first operand. */
  DATAMUNGE_NN_FORMULA_MEAN,    /**< Mean of all elements. */
  DATAMUNGE_NN_FORMULA_EXPAND_AXIS_ONE, /**< Insert a singleton dimension at axis one. */
  DATAMUNGE_NN_FORMULA_NEGATE,          /**< Negate each element. */
  DATAMUNGE_NN_FORMULA_DETACH,   /**< Read the first operand without its differentiation history. */
  DATAMUNGE_NN_FORMULA_SUM_LAST, /**< Sum over the last axis and remove that dimension. */
  DATAMUNGE_NN_FORMULA_SUM_LAST_TWO, /**< Sum jointly over the two trailing axes. */
  DATAMUNGE_NN_FORMULA_SOFTMAX,      /**< Softmax over the last axis. */
  DATAMUNGE_NN_FORMULA_LOG_SOFTMAX   /**< Log-softmax over the last axis. */
} datamunge_nn_FormulaOp;

/** @brief One instruction in a tensor formula. */
typedef struct datamunge_nn_FormulaStep {
  datamunge_nn_FormulaOp op;     /**< Primitive to evaluate. */
  size_t                 dest;   /**< Writable slot, possibly also an operand. */
  size_t                 lhs;    /**< First tensor operand. */
  size_t                 rhs;    /**< Second tensor operand for binary operations. */
  double                 scalar; /**< Scalar value for operations that take one. */
} datamunge_nn_FormulaStep;

/** @brief Synchronous tensor primitives and caller-owned workspace. */
typedef struct datamunge_nn_FormulaBackend {
  void* user; /**< State passed to callbacks. */
  /** @brief Read layout metadata for a workspace slot.
   *  Dimensions must remain readable until the next operation that writes the slot, or until
   *  the formula returns. */
  datamunge_status (*layout)(void* user, size_t input, datamunge_nn_FormulaLayout* layout);
  /** @brief Read operands before writing the destination, and return any operation failure. */
  datamunge_status (*apply)(void* user, const datamunge_nn_FormulaStep* step);
} datamunge_nn_FormulaBackend;

/** @brief Run a sequence of primitives, with the backend controlling recording and storage.
 *  @param backend Evaluation callback and workspace. The layout callback is optional here.
 *  @param steps Borrowed instructions in execution order.
 *  @param count Number of instructions. Zero allows NULL steps.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, or the first callback failure.
 *  @par Example
 *  @code{.c}
 *  datamunge_nn_FormulaBackend backend = {0};
 *  datamunge_status status = datamunge_nn_formula_run(&backend, NULL, 0);
 *  // An empty sequence succeeds.
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_nn_formula_run(
    const datamunge_nn_FormulaBackend* backend,
    const datamunge_nn_FormulaStep*    steps,
    size_t                             count);

DATAMUNGE_C_END
#endif
