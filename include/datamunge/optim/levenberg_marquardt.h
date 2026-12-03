/** @file levenberg_marquardt.h
 *  @brief Levenberg-Marquardt nonlinear least squares over C residual callbacks.
 *
 *  C++: datamunge/optim/levenberg_marquardt.hpp (class LevenbergMarquardt) wraps this API.
 */
#ifndef DATAMUNGE_OPTIM_LEVENBERG_MARQUARDT_H
#define DATAMUNGE_OPTIM_LEVENBERG_MARQUARDT_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/optim/function_types.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief LevenbergMarquardt controls (the C++ LevenbergMarquardtOptions, same defaults). */
typedef struct datamunge_optim_LevenbergMarquardtOptions {
  double initial_damping; /**< Positive initial diagonal shift (C++ default 1e-3). */
  size_t max_iterations;  /**< Maximum trial steps (default 200). */
  double tolerance;       /**< Step-norm stop (default 1e-8). */
} datamunge_optim_LevenbergMarquardtOptions;

/** @brief The C++ default controls. */
DATAMUNGE_C_API datamunge_optim_LevenbergMarquardtOptions datamunge_optim_LevenbergMarquardtOptions_default(void);

/** @brief Minimizes 0.5 |r(x)|^2 from @p coordinates, updating them in place.
 *
 *  Solves (J'J + d I) b = -J'r without pivoting; accepts the step when the half sum of squares
 *  decreases (d *= 0.3), else d *= 10; stops when |b| is at most the tolerance.
 *  @param options Controls.  @param function The residuals (non-NULL callbacks).
 *  @param coordinates Start point, overwritten with the final point.  @param n Dimension.
 *  @param value Receives the half residual sum of squares at the final point.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("LevenbergMarquardt: initial_damping
 *          must be positive"); DATAMUNGE_NO_MEMORY; or a callback's failure. */
DATAMUNGE_C_API datamunge_status datamunge_optim_LevenbergMarquardt_optimize(
    const datamunge_optim_LevenbergMarquardtOptions* options,
    const datamunge_optim_ResidualFunction* function, double* coordinates, size_t n, double* value);

DATAMUNGE_C_END

#endif /* DATAMUNGE_OPTIM_LEVENBERG_MARQUARDT_H */
