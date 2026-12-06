/** @file losses.h
 *  @brief Differentiable tensor loss formulas. C++: losses.hpp. */
#ifndef DATAMUNGE_NN_LOSSES_H
#define DATAMUNGE_NN_LOSSES_H

#include <datamunge/base/status.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Reduction over all elements of a loss tensor. */
typedef enum datamunge_nn_Reduction {
  DATAMUNGE_NN_REDUCTION_NONE, /**< Keep every element. */
  DATAMUNGE_NN_REDUCTION_MEAN, /**< Average all elements. */
  DATAMUNGE_NN_REDUCTION_SUM   /**< Sum all elements. */
} datamunge_nn_Reduction;

/** @brief Loss formulas executed by the native dispatcher. */
typedef enum datamunge_nn_Loss {
  DATAMUNGE_NN_LOSS_REDUCE,  /**< Apply only the final reduction to slot 0. */
  DATAMUNGE_NN_LOSS_SOFTMAX, /**< Dense softmax cross-entropy, logits and target probabilities. */
  DATAMUNGE_NN_LOSS_SPARSE,  /**< Softmax cross-entropy with integer labels on the last axis. */
  DATAMUNGE_NN_LOSS_SIGMOID, /**< Stable binary cross-entropy from logits and labels. */
  DATAMUNGE_NN_LOSS_MSE,     /**< Squared errors, predictions and targets. */
  DATAMUNGE_NN_LOSS_MAE,     /**< Absolute errors, predictions and targets. */
  DATAMUNGE_NN_LOSS_HUBER,   /**< Elementwise Huber function of the error tensor in slot 0. */
  DATAMUNGE_NN_LOSS_HUBER_PAIR,  /**< Huber of the difference between prediction and target. */
  DATAMUNGE_NN_LOSS_KL_GAUSSIAN, /**< KL divergence, with mean and log variance of q then p. */
  DATAMUNGE_NN_LOSS_KL_STANDARD, /**< KL divergence from mean and log variance to a standard normal.
                                  */
  DATAMUNGE_NN_LOSS_HINGE        /**< Margin loss on scores and labels in {-1, +1}. */
} datamunge_nn_Loss;

/** @brief Tensor primitives used to evaluate losses and retain differentiation history. */
typedef enum datamunge_nn_LossOp {
  DATAMUNGE_NN_LOSS_OP_ADD,        /**< Add a and b. */
  DATAMUNGE_NN_LOSS_OP_SUBTRACT,   /**< Subtract b from a. */
  DATAMUNGE_NN_LOSS_OP_MULTIPLY,   /**< Multiply a and b. */
  DATAMUNGE_NN_LOSS_OP_DIVIDE,     /**< Divide a by b. */
  DATAMUNGE_NN_LOSS_OP_ADD_NUMBER, /**< Add number to a. */
  DATAMUNGE_NN_LOSS_OP_SUB_NUMBER, /**< Subtract number from a. */
  DATAMUNGE_NN_LOSS_OP_NUMBER_SUB, /**< Subtract a from number. */
  DATAMUNGE_NN_LOSS_OP_SCALE,      /**< Multiply a by number. */
  DATAMUNGE_NN_LOSS_OP_CAST_LIKE,  /**< Cast a to floating dtype corresponding to b. */
  DATAMUNGE_NN_LOSS_OP_ONE_HOT, /**< One-hot a with integer classes, in floating dtype corresponding
                                   to b. */
  DATAMUNGE_NN_LOSS_OP_LOG_SOFTMAX, /**< Log-softmax of a on integer axis. */
  DATAMUNGE_NN_LOSS_OP_SUM_AXIS,    /**< Sum a on integer axis without retaining the axis. */
  DATAMUNGE_NN_LOSS_OP_SUM,         /**< Sum all elements of a. */
  DATAMUNGE_NN_LOSS_OP_MEAN,        /**< Mean of all elements of a. */
  DATAMUNGE_NN_LOSS_OP_NEGATE,      /**< Negate a. */
  DATAMUNGE_NN_LOSS_OP_NONNEGATIVE, /**< Compare a >= 0. */
  DATAMUNGE_NN_LOSS_OP_WHERE,       /**< Choose b or c according to Boolean tensor a. */
  DATAMUNGE_NN_LOSS_OP_EXP,         /**< Elementwise exponential of a. */
  DATAMUNGE_NN_LOSS_OP_LOG1P,       /**< Elementwise log(1 + a). */
  DATAMUNGE_NN_LOSS_OP_ABS,         /**< Elementwise absolute value of a. */
  DATAMUNGE_NN_LOSS_OP_MINIMUM,     /**< Minimum of a and number converted to a matching scalar. */
  DATAMUNGE_NN_LOSS_OP_SQUARE,      /**< Elementwise square of a. */
  DATAMUNGE_NN_LOSS_OP_SQUARE_DIFF, /**< Elementwise squared difference between a and b. */
  DATAMUNGE_NN_LOSS_OP_RELU         /**< Elementwise max(a, 0). */
} datamunge_nn_LossOp;

/** @brief One tensor primitive with its input slots and scalar parameters. */
typedef struct datamunge_nn_LossStep {
  datamunge_nn_LossOp op;      /**< Primitive to evaluate. */
  size_t              a;       /**< First input slot. */
  size_t              b;       /**< Second input slot when used. */
  size_t              c;       /**< Third input slot for selection. */
  int64_t             integer; /**< Axis or class count when used. */
  double              number;  /**< Numeric scalar when used. */
} datamunge_nn_LossStep;

/** @brief Number of slots to provide when evaluating a loss. */
enum { DATAMUNGE_NN_LOSS_SLOTS = 20 /**< Total input and temporary slots. */ };

/** @brief Synchronous tensor operations over memory owned by a caller.
 *
 *  Populate slots 0 through the last input before invoking the loss. The
 *  evaluator writes only slots 4 and above, using each at most once per call.
 *  The caller can reuse a workspace across calls after resetting its slots.
 *  Unused fields of a step can be ignored. On error, release any intermediate
 *  values already stored in the workspace according to the backend's ownership. */
typedef struct datamunge_nn_LossBackend {
  void* user; /**< Backend workspace provided to each callback. */
  datamunge_status (*shape)(void* user, size_t slot, const int64_t** dims, size_t* rank);
  /**< Borrow dimensions until datamunge_nn_loss() returns or the slot is discarded. */
  datamunge_status (*apply)(void* user, size_t dest, datamunge_nn_LossStep step);
  /**< Evaluate a primitive and store its result in dest, retaining autograd when enabled. */
  void (*discard)(void* user, size_t slot);
  /**< Optional. Release a temporary slot after its last use. Do not alter diagnostics. */
} datamunge_nn_LossBackend;

/** @brief Evaluate a loss with differentiable primitives over the backend's tensor slots.
 *
 *  Binary losses take inputs in slots 0 and 1. Gaussian KL consumes q mean,
 *  q log variance, p mean, and p log variance in slots 0 through 3. Unary
 *  Huber and reduction use slot 0. Intermediate results stay in the caller's
 *  workspace. The elementwise Huber and both KL formulas ignore reduction.
 *  @param loss Formula to evaluate.
 *  @param backend Tensor callbacks and workspace of DATAMUNGE_NN_LOSS_SLOTS slots.
 *  @param reduction Final reduction. Other enum values act like NONE.
 *  @param parameter Label smoothing for cross-entropy, or delta for Huber.
 *  @param axis Dense softmax class axis, which may be negative. Ignored for other losses.
 *  @param out Receives the result slot on success.
 *  @return DATAMUNGE_OK or an argument, allocation or backend error.
 *  @par Example
 *  @code{.c}
 *  #include <datamunge/nn/losses.h>
 *  // Slot 0 holds predictions and slot 1 holds targets.
 *  datamunge_status mean_squared_error(const datamunge_nn_LossBackend* backend, size_t* result) {
 *    const datamunge_nn_Loss kind = DATAMUNGE_NN_LOSS_MSE;
 *    return datamunge_nn_loss(kind, backend, DATAMUNGE_NN_REDUCTION_MEAN, 0, 0, result);
 *  }
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_nn_loss(
    datamunge_nn_Loss               loss,
    const datamunge_nn_LossBackend* backend,
    int                             reduction,
    double                          parameter,
    int64_t                         axis,
    size_t*                         out);

DATAMUNGE_C_END
#endif
