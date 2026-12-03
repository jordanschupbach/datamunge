/** @file newton.h
 *  @brief Damped Newton's method (Gaussian elimination with partial pivoting) over C
 *         gradient and Hessian callbacks.
 *
 *  C++: datamunge/optim/newton.hpp (class Newton) wraps this API.
 */
#ifndef DATAMUNGE_OPTIM_NEWTON_H
#define DATAMUNGE_OPTIM_NEWTON_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/optim/function_types.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Newton controls (the C++ NewtonOptions, same defaults). */
typedef struct datamunge_optim_NewtonOptions {
  size_t max_iterations; /**< Maximum Newton steps (C++ default 100). */
  double tolerance;      /**< Gradient-norm stop (default 1e-8). */
  double damping;        /**< Fixed diagonal Hessian shift (default 1e-10). */
} datamunge_optim_NewtonOptions;

/** @brief The C++ default controls. */
DATAMUNGE_C_API datamunge_optim_NewtonOptions datamunge_optim_NewtonOptions_default(void);

/** @brief Runs damped Newton steps from @p coordinates, updating them in place.
 *
 *  Each step solves (H + damping I) d = g by Gaussian elimination with partial pivoting and
 *  sets x -= d; stops when the gradient norm is at most the tolerance.
 *  @param options Controls.  @param function The objective (non-NULL callbacks).
 *  @param coordinates Start point, overwritten with the final point.  @param n Dimension.
 *  @param value Receives the objective at the final point.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Newton: singular Hessian" when a pivot
 *          is below 1e-15 in magnitude); DATAMUNGE_NO_MEMORY; or a callback's failure. */
DATAMUNGE_C_API datamunge_status datamunge_optim_Newton_optimize(const datamunge_optim_NewtonOptions* options,
                                                                 const datamunge_optim_HessianFunction* function,
                                                                 double* coordinates, size_t n, double* value);

DATAMUNGE_C_END

#endif /* DATAMUNGE_OPTIM_NEWTON_H */
