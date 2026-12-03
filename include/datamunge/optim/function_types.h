/** @file function_types.h
 *  @brief C callback tables for the optimizer objective interfaces.
 *
 *  Each table is a `void* self` plus function pointers, one per virtual method of the C++
 *  interface it backs. Vector- and matrix-valued callbacks hand back callee-owned storage
 *  (`*out` plus its size), which must stay valid until the next call of the same callback on
 *  the same table; optimizers copy what they keep. Matrices are row-major and dense.
 *  A callback returns DATAMUNGE_OK or a failure status, which the optimizer returns unchanged.
 *
 *  C++: datamunge/optim/function_types.hpp (ArbitraryFunction, DifferentiableFunction, ...) and
 *  datamunge/optim/multi_objective.hpp (MultiObjectiveFunction).
 *  The C++ adapters that expose those classes through these tables live in
 *  datamunge/optim/detail/function_bridge.hpp.
 */
#ifndef DATAMUNGE_OPTIM_FUNCTION_TYPES_H
#define DATAMUNGE_OPTIM_FUNCTION_TYPES_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Scalar objective at @p x (n coordinates); writes the value to @p value. */
typedef datamunge_status (
    *datamunge_optim_EvaluateFn)(void* self, const double* x, size_t n, double* value);
/** @brief Vector-valued callback at @p x: sets @p out to callee-owned storage of @p size values. */
typedef datamunge_status (*datamunge_optim_VectorFn)(
    void*          self,
    const double*  x,
    size_t         n,
    const double** out,
    size_t*        size);
/** @brief Matrix-valued callback at @p x: sets @p out to a callee-owned row-major @p rows x @p cols
 * matrix. */
typedef datamunge_status (*datamunge_optim_MatrixFn)(
    void*          self,
    const double*  x,
    size_t         n,
    const double** out,
    size_t*        rows,
    size_t*        cols);
/** @brief Proximal operator of the non-smooth part at @p point with step @p step (callee-owned
 * output). */
typedef datamunge_status (*datamunge_optim_ProximalFn)(
    void*          self,
    const double*  point,
    size_t         n,
    double         step,
    const double** out,
    size_t*        size);
/** @brief Number of additive terms of a separable objective. */
typedef datamunge_status (*datamunge_optim_CountFn)(void* self, size_t* count);
/** @brief Term @p i of a separable objective at @p x. */
typedef datamunge_status (
    *datamunge_optim_TermFn)(void* self, const double* x, size_t n, size_t i, double* value);
/** @brief Gradient of term @p i at @p x (callee-owned output). */
typedef datamunge_status (*datamunge_optim_TermVectorFn)(
    void*          self,
    const double*  x,
    size_t         n,
    size_t         i,
    const double** out,
    size_t*        size);

/** @brief Derivative-free objective (C++ ArbitraryFunction). */
typedef struct datamunge_optim_ArbitraryFunction {
  void*                      self;     /**< Passed to every callback. */
  datamunge_optim_EvaluateFn evaluate; /**< Objective value. */
} datamunge_optim_ArbitraryFunction;

/** @brief Objective with an exact gradient (C++ DifferentiableFunction). */
typedef struct datamunge_optim_DifferentiableFunction {
  void*                      self;     /**< Passed to every callback. */
  datamunge_optim_EvaluateFn evaluate; /**< Objective value. */
  datamunge_optim_VectorFn   gradient; /**< Gradient; at least n values. */
} datamunge_optim_DifferentiableFunction;

/** @brief Smooth part with gradient plus a proximal operator (C++ ProximalFunction). */
typedef struct datamunge_optim_ProximalFunction {
  void*                      self;     /**< Passed to every callback. */
  datamunge_optim_EvaluateFn evaluate; /**< Full objective value. */
  datamunge_optim_VectorFn   gradient; /**< Gradient of the smooth part; at least n values. */
  datamunge_optim_ProximalFn proximal; /**< Proximal operator; at least n values. */
} datamunge_optim_ProximalFunction;

/** @brief Objective with gradient and Hessian (C++ HessianFunction). */
typedef struct datamunge_optim_HessianFunction {
  void*                      self;     /**< Passed to every callback. */
  datamunge_optim_EvaluateFn evaluate; /**< Objective value. */
  datamunge_optim_VectorFn   gradient; /**< Gradient; at least n values. */
  datamunge_optim_MatrixFn   hessian;  /**< Hessian matrix. */
} datamunge_optim_HessianFunction;

/** @brief Objective with equality constraints c(x) = 0 (C++ EqualityConstrainedFunction). */
typedef struct datamunge_optim_EqualityConstrainedFunction {
  void*                      self;                /**< Passed to every callback. */
  datamunge_optim_EvaluateFn evaluate;            /**< Objective value. */
  datamunge_optim_VectorFn   gradient;            /**< Objective gradient; at least n values. */
  datamunge_optim_VectorFn   constraints;         /**< Constraint values (m of them). */
  datamunge_optim_MatrixFn   constraint_jacobian; /**< m x n (or wider) constraint Jacobian. */
} datamunge_optim_EqualityConstrainedFunction;

/** @brief Objective with inequality constraints (C++ InequalityConstrainedFunction). */
typedef struct datamunge_optim_InequalityConstrainedFunction {
  void*                      self;                /**< Passed to every callback. */
  datamunge_optim_EvaluateFn evaluate;            /**< Objective value. */
  datamunge_optim_VectorFn   gradient;            /**< Objective gradient; at least n values. */
  datamunge_optim_VectorFn   inequalities;        /**< Inequality constraint values. */
  datamunge_optim_MatrixFn   inequality_jacobian; /**< Inequality constraint Jacobian. */
} datamunge_optim_InequalityConstrainedFunction;

/** @brief Residual vector and its Jacobian (C++ ResidualFunction). */
typedef struct datamunge_optim_ResidualFunction {
  void*                    self;      /**< Passed to every callback. */
  datamunge_optim_VectorFn residuals; /**< Residual vector. */
  datamunge_optim_MatrixFn jacobian;  /**< Residual Jacobian. */
} datamunge_optim_ResidualFunction;

/** @brief Sum of independent terms (C++ SeparableFunction). */
typedef struct datamunge_optim_SeparableFunction {
  void*                      self;          /**< Passed to every callback. */
  datamunge_optim_EvaluateFn evaluate;      /**< Full objective value. */
  datamunge_optim_CountFn    num_functions; /**< Number of terms. */
  datamunge_optim_TermFn     evaluate_term; /**< One term. */
} datamunge_optim_SeparableFunction;

/** @brief Differentiable sum of independent terms (C++ DifferentiableSeparableFunction). */
typedef struct datamunge_optim_DifferentiableSeparableFunction {
  void*                        self;          /**< Passed to every callback. */
  datamunge_optim_EvaluateFn   evaluate;      /**< Full objective value. */
  datamunge_optim_VectorFn     gradient;      /**< Full gradient; at least n values. */
  datamunge_optim_CountFn      num_functions; /**< Number of terms. */
  datamunge_optim_TermFn       evaluate_term; /**< One term. */
  datamunge_optim_TermVectorFn gradient_term; /**< Gradient of one term; at least n values. */
} datamunge_optim_DifferentiableSeparableFunction;

/** @brief Vector-valued multi-objective function (C++ MultiObjectiveFunction), shared by the
 *         multi-objective solvers (MOEA/D, NSGA-II, SPEA2).
 *
 *  @c evaluate sets its output to callee-owned storage of the objective vector at x, valid until
 *  the next call; each solver fixes the objective count from its first call and checks later
 *  calls against it. */
typedef struct datamunge_optim_MultiObjectiveFunction {
  void*                    self;     /**< Passed to every callback. */
  datamunge_optim_VectorFn evaluate; /**< Objective vector at x. */
} datamunge_optim_MultiObjectiveFunction;

/** @brief Calls a gradient-like callback and requires at least @p n values back.
 *  @param fn The callback.  @param self Its table's self.  @param x Point.  @param n Dimension.
 *  @param out Receives the callee-owned values.  @param size Receives their count (may be NULL).
 *  @return DATAMUNGE_OK, the callback's status, or DATAMUNGE_INVALID_ARGUMENT when it returned
 *          fewer than @p n values ("<what> returned <k> values for <n> coordinates"). */
static inline datamunge_status datamunge_optim_call_vector(
    datamunge_optim_VectorFn fn,
    void*                    self,
    const double*            x,
    size_t                   n,
    const char*              what,
    const double**           out,
    size_t*                  size) {
  size_t                 count  = 0;
  const datamunge_status status = fn(self, x, n, out, &count);
  if (status != DATAMUNGE_OK)
    return status;
  if (count < n)
    return datamunge_error(
        DATAMUNGE_INVALID_ARGUMENT, "%s returned %zu values for %zu coordinates", what, count, n);
  if (size)
    *size = count;
  return DATAMUNGE_OK;
}

DATAMUNGE_C_END

#endif /* DATAMUNGE_OPTIM_FUNCTION_TYPES_H */
