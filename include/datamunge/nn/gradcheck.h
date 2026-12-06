/** @file gradcheck.h
 *  @brief Numerical and automatic Jacobian comparisons. C++: gradcheck.hpp. */
#ifndef DATAMUNGE_NN_GRADCHECK_H
#define DATAMUNGE_NN_GRADCHECK_H

#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Displacement and elementwise comparison tolerances. */
typedef struct datamunge_nn_GradcheckOptions {
  double eps;  /**< Central-difference displacement. */
  double atol; /**< Absolute allowance. */
  double rtol; /**< Allowance proportional to the numeric derivative magnitude. */
} datamunge_nn_GradcheckOptions;

/** @brief Maximum error and the first failed comparison, when any. */
typedef struct datamunge_nn_GradcheckResult {
  bool   ok;            /**< True when every comparison passes. */
  double max_abs_error; /**< Largest observed absolute error. */
  size_t input;         /**< Input index of the first failure. */
  size_t entry;         /**< Flat row-major Jacobian index of the first failure. */
  double analytical;    /**< Automatic derivative at the first failure. */
  double numerical;     /**< Numerical derivative at the first failure. */
} datamunge_nn_GradcheckResult;

/** @brief Choice of central differences or automatic differentiation. */
typedef enum datamunge_nn_JacobianKind {
  DATAMUNGE_NN_JACOBIAN_NUMERICAL, /**< Use two evaluations per input element. */
  DATAMUNGE_NN_JACOBIAN_ANALYTICAL /**< Use one seeded backward pass per output element. */
} datamunge_nn_JacobianKind;

/** @brief Dimensions and flags for a new Jacobian. */
typedef struct datamunge_nn_GradcheckProblem {
  size_t  rows;  /**< Flattened output element count. */
  size_t  cols;  /**< Flattened selected-input element count. */
  double* input; /**< Numeric phase only. Mutable input values, restored after each displacement
                    pair. */
  bool tracked;  /**< Analytical phase only. Whether there is history to differentiate. */
} datamunge_nn_GradcheckProblem;

/** @brief Borrowed flat values from one backend operation. */
typedef struct datamunge_nn_GradcheckValues {
  const double* data;  /**< Values valid until the next backend call or end of the Jacobian. */
  size_t        count; /**< Number of values. */
} datamunge_nn_GradcheckValues;

/** @brief Synchronous tensor primitives used by the check.
 *
 *  begin and end delimit a single Jacobian, even when a callback fails.
 *  The caller owns input values and temporary output values. Numeric sample
 *  evaluates with the current input array from begin. Seeded backward returns
 *  a row, or a NULL data pointer for an unused input. */
typedef struct datamunge_nn_GradcheckBackend {
  void* user; /**< Borrowed state supplied to every callback. */
  datamunge_status (*tracked)(void* user, size_t input, bool* out);
  /**< Report whether an input is eligible, treating undefined handles as false. */
  datamunge_status (*begin)(
      void*                          user,
      datamunge_nn_JacobianKind      kind,
      size_t                         input,
      datamunge_nn_GradcheckProblem* out);
  /**< Prepare independent inputs, evaluate the original point, and describe the Jacobian. */
  datamunge_status (*sample)(void* user, datamunge_nn_GradcheckValues* out);
  /**< Evaluate and flatten the function at the current numeric displacement. */
  datamunge_status (*row)(void* user, size_t row, datamunge_nn_GradcheckValues* out);
  /**< Seed the chosen output coordinate and flatten its input gradient. */
  void (*end)(void* user);
  /**< Drop the Jacobian's temporary state without changing the pending diagnostic. */
} datamunge_nn_GradcheckBackend;

/** @brief Callback reserving a writable row-major result matrix at its actual size. */
typedef datamunge_status (
    *datamunge_nn_GradcheckReserve)(void* user, size_t rows, size_t cols, double** out);

/** @brief Write a Jacobian into storage reserved by the caller.
 *  @param backend Borrowed tensor callbacks.
 *  @param kind Numerical or analytical phase.
 *  @param input Selected input index.
 *  @param eps Central displacement, ignored by the analytical phase.
 *  @param reserve Allocates a row-major matrix and supplies its data pointer. A zero-sized
 *         result can have a NULL data pointer. Storage is owned by the callback's caller.
 *  @param user Context passed to reserve.
 *  @return DATAMUNGE_OK or an argument, extent, or callback error. On error, the
 *          destination may hold partially populated results. */
DATAMUNGE_C_API datamunge_status datamunge_nn_gradcheck_jacobian(
    const datamunge_nn_GradcheckBackend* backend,
    datamunge_nn_JacobianKind            kind,
    size_t                               input,
    double                               eps,
    datamunge_nn_GradcheckReserve        reserve,
    void*                                user);

/** @brief Check each eligible input against central differences.
 *  @param backend Borrowed tensor callbacks.
 *  @param count Number of inputs.
 *  @param options Displacement and tolerances, used as provided.
 *  @param out Receives the check result on success, including a failed comparison.
 *  @return DATAMUNGE_OK or an argument, extent, allocation or callback error. */
DATAMUNGE_C_API datamunge_status datamunge_nn_gradcheck(
    const datamunge_nn_GradcheckBackend* backend,
    size_t                               count,
    datamunge_nn_GradcheckOptions        options,
    datamunge_nn_GradcheckResult*        out);

/** @brief Pick between an existing or a zero gradient when constructing a projected first
 * derivative. */
typedef enum datamunge_nn_GradcheckPart {
  DATAMUNGE_NN_GRADCHECK_ZERO, /**< Untracked output, so use a flat zero shaped like the input. */
  DATAMUNGE_NN_GRADCHECK_MISSING, /**< Unused input, so use a flattened zero with the input's
                                     layout. */
  DATAMUNGE_NN_GRADCHECK_GRADIENT /**< Flatten the computed gradient. */
} datamunge_nn_GradcheckPart;

/** @brief Tensor operations for evaluating a fixed projection of first derivatives. */
typedef struct datamunge_nn_GradcheckProjection {
  void* user;                                            /**< Local projected-function workspace. */
  datamunge_status (*output)(void* user, bool* tracked); /**< Evaluate the original function. */
  datamunge_status (*differentiate)(
      void* user); /**< Compute gradients of the fixed output projection. */
  bool (*defined)(void* user, size_t part); /**< Whether the selected gradient exists. */
  datamunge_status (*append)(void* user, size_t part, datamunge_nn_GradcheckPart kind);
  /**< Flatten a selected gradient or its zero equivalent. */
  datamunge_status (*join)(void* user); /**< Concatenate the flattened gradients into one tensor. */
} datamunge_nn_GradcheckProjection;

/** @brief Evaluate and concatenate the selected derivatives of a fixed output projection.
 *  @param projection Tensor callbacks for one function evaluation.
 *  @param parts Number of selected inputs.
 *  @return DATAMUNGE_OK or an argument or callback error. */
DATAMUNGE_C_API datamunge_status
datamunge_nn_gradcheck_project(const datamunge_nn_GradcheckProjection* projection, size_t parts);

/** @brief Callbacks that establish the fixed first-order map for second-order checks. */
typedef struct datamunge_nn_GradgradcheckBackend {
  const datamunge_nn_GradcheckBackend*
      jacobians; /**< Tensor callbacks for the projected first derivatives. */
  datamunge_status (*probe)(void* user, uint64_t seed);
  /**< Evaluate the original function without recording and draw its fixed cotangent. */
  datamunge_status (*select)(void* user, const size_t* indices, size_t count);
  /**< Activate the projected map for the selected input indices. The array is borrowed
   *   until clear is called. */
  void (*clear)(void* user);
  /**< Drop the projection without changing the pending diagnostic, even after a callback fails. */
} datamunge_nn_GradgradcheckBackend;

/** @brief Check second derivatives of a deterministic projection of the original output.
 *  @param backend Callbacks to establish the projection and evaluate its Jacobians.
 *  @param count Number of original inputs.
 *  @param options Central-difference displacement and tolerances.
 *  @param out Receives the result on success.
 *  @return DATAMUNGE_OK or an argument, extent, allocation or callback error. */
DATAMUNGE_C_API datamunge_status datamunge_nn_gradgradcheck(
    const datamunge_nn_GradgradcheckBackend* backend,
    size_t                                   count,
    datamunge_nn_GradcheckOptions            options,
    datamunge_nn_GradcheckResult*            out);

DATAMUNGE_C_END
#endif
