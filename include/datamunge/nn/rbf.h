/** @file rbf.h
 *  @brief Differentiable Gaussian radial-basis features. C++: rbf.hpp. */
#ifndef DATAMUNGE_NN_RBF_H
#define DATAMUNGE_NN_RBF_H

#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Metadata borrowed from an input tensor. */
typedef struct datamunge_nn_RbfInput {
  const int64_t* shape;   /**< Axis lengths, valid until datamunge_nn_rbf_features() returns. */
  size_t         rank;    /**< Number of axes, zero for an undefined input. */
  int            dtype;   /**< datamunge_nn_DType representation. */
  int            backend; /**< datamunge_compute_Backend device type. */
} datamunge_nn_RbfInput;

/** @brief Numerical primitives that the RBF algorithm evaluates on its tensor workspace. */
typedef enum datamunge_nn_RbfOp {
  DATAMUNGE_NN_RBF_RESHAPE,  /**< Reshape the first operand to the three axes in shape. */
  DATAMUNGE_NN_RBF_SUBTRACT, /**< Subtract the second operand from the first with broadcasting. */
  DATAMUNGE_NN_RBF_DIVIDE,   /**< Divide the first operand by scalar. */
  DATAMUNGE_NN_RBF_SQUARE,   /**< Square each element of the first operand. */
  DATAMUNGE_NN_RBF_SUM_LAST, /**< Sum over the last axis of the rank-three first operand. */
  DATAMUNGE_NN_RBF_SCALE,    /**< Multiply the first operand by scalar. */
  DATAMUNGE_NN_RBF_EXP       /**< Take the elementwise exponential of the first operand. */
} datamunge_nn_RbfOp;

/** @brief One tensor operation to execute and store in the indicated workspace slot. */
typedef struct datamunge_nn_RbfStep {
  datamunge_nn_RbfOp op;       /**< Operation to evaluate. */
  size_t             dest;     /**< Destination slot of the result. */
  size_t             input;    /**< First operand slot. */
  size_t             other;    /**< Second operand slot for subtraction. */
  int64_t            shape[3]; /**< Destination axes for reshape. */
  double             scalar;   /**< Scalar for division or multiplication. */
} datamunge_nn_RbfStep;

/** @brief Size of the caller-owned tensor workspace. */
enum { DATAMUNGE_NN_RBF_SLOTS = 10 /**< Two inputs plus eight temporary or result slots. */ };

/** @brief Tensor operations over caller-owned values.
 *
 *  The workspace starts with observations in slot zero and centers in slot
 *  one. During execution the library writes only the subsequent slots, each
 *  at most once. The caller owns all workspace values and cleans up any
 *  partial results if a callback fails. Operations must preserve autograd
 *  history when the backend is recording. */
typedef struct datamunge_nn_RbfBackend {
  void* user; /**< Workspace context supplied to both callbacks. */
  datamunge_status (*finite)(void* user, size_t slot, bool* out);
  /**< Report whether every element of a slot is finite, including an empty slot. */
  datamunge_status (*apply)(void* user, const datamunge_nn_RbfStep* step);
  /**< Execute the borrowed step synchronously and set its destination slot. */
  void (*discard)(void* user, size_t slot);
  /**< Optional. Release a temporary after its final use, preserving any error. */
} datamunge_nn_RbfBackend;

/** @brief Evaluate Gaussian activations for each observation-center pair.
 *
 *  For observations [N,D] and centers [K,D] this computes
 *  exp(-0.5 * sum_d(((x-c)/width)^2)) with output shape [N,K].
 *  D must be positive. N or K can be zero. Both input tensors must use the
 *  same floating CPU dtype. Inputs and actual squared distances are checked
 *  for nonfinite values before publishing an output slot.
 *  @param input Observation tensor metadata.
 *  @param centers Center tensor metadata.
 *  @param width Positive finite Gaussian width, representable in the input dtype.
 *  @param max_elements Ceiling for N*K*D, with zero disabling the policy.
 *  @param backend Borrowed tensor backend with DATAMUNGE_NN_RBF_SLOTS workspace slots.
 *  @param out Receives the slot of the [N,K] result on success.
 *  @return DATAMUNGE_OK or an argument, length, overflow or backend error.
 *  @par Example
 *  @code{.c}
 *  #include <datamunge/nn/rbf.h>
 *  datamunge_status gaussian_basis(datamunge_nn_RbfInput x, datamunge_nn_RbfInput c,
 *                                const datamunge_nn_RbfBackend* backend, size_t* result) {
 *    return datamunge_nn_rbf_features(x, c, 1.0, 1000000, backend, result);
 *  }
 *  @endcode */
DATAMUNGE_C_API datamunge_status datamunge_nn_rbf_features(
    datamunge_nn_RbfInput          input,
    datamunge_nn_RbfInput          centers,
    double                         width,
    size_t                         max_elements,
    const datamunge_nn_RbfBackend* backend,
    size_t*                        out);

DATAMUNGE_C_END
#endif
