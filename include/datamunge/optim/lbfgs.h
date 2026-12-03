/** @file lbfgs.h
 *  @brief Limited-memory BFGS with a weak-Wolfe bisection line search over C gradient callbacks.
 *
 *  C++: datamunge/optim/lbfgs.hpp (class LBFGS) wraps this API.
 */
#ifndef DATAMUNGE_OPTIM_LBFGS_H
#define DATAMUNGE_OPTIM_LBFGS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/optim/function_types.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief LBFGS controls (the C++ LBFGSOptions, same defaults). */
typedef struct datamunge_optim_LBFGSOptions {
  size_t max_iterations;          /**< Maximum outer iterations (C++ default 500). */
  double tolerance;               /**< Gradient-norm and value-change stop (default 1e-8). */
  size_t history_size;            /**< Maximum stored curvature pairs (default 10). */
  double armijo_c1;               /**< Sufficient-decrease fraction (default 1e-4). */
  double wolfe_c2;                /**< Weak-Wolfe curvature fraction (default 0.9). */
  size_t max_line_search_trials;  /**< Line-search trials per iteration (default 50). */
} datamunge_optim_LBFGSOptions;

/** @brief The C++ default controls. */
DATAMUNGE_C_API datamunge_optim_LBFGSOptions datamunge_optim_LBFGSOptions_default(void);

/** @brief Runs LBFGS from @p coordinates, updating them in place.
 *
 *  Two-loop recursion over the last history_size (s, y) pairs (pairs with s.y <= 1e-12 are
 *  skipped); steepest descent when the direction is not a descent direction. Stops on a small
 *  gradient norm, a small value change, or a line search that never satisfied Armijo.
 *  @param options Controls.  @param function The objective (non-NULL callbacks).
 *  @param coordinates Start point, overwritten with the final point.  @param n Dimension.
 *  @param value Receives the objective at the final point.
 *  @return DATAMUNGE_OK; DATAMUNGE_NO_MEMORY; or a callback's failure. */
DATAMUNGE_C_API datamunge_status datamunge_optim_LBFGS_optimize(const datamunge_optim_LBFGSOptions* options,
    const datamunge_optim_DifferentiableFunction* function, double* coordinates, size_t n, double* value);

DATAMUNGE_C_END

#endif /* DATAMUNGE_OPTIM_LBFGS_H */
