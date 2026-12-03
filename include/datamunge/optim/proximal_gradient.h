/** @file proximal_gradient.h
 *  @brief Proximal gradient descent (forward-backward splitting) over C callbacks.
 *
 *  C++: datamunge/optim/proximal_gradient.hpp (class ProximalGradient) wraps this API.
 */
#ifndef DATAMUNGE_OPTIM_PROXIMAL_GRADIENT_H
#define DATAMUNGE_OPTIM_PROXIMAL_GRADIENT_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/optim/function_types.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief ProximalGradient controls (the C++ ProximalGradientOptions, same defaults). */
typedef struct datamunge_optim_ProximalGradientOptions {
  double step_size;      /**< Positive step (C++ default 0.01). */
  size_t max_iterations; /**< Maximum updates (default 10000). */
  double tolerance;      /**< Displacement-norm stop (default 1e-8). */
} datamunge_optim_ProximalGradientOptions;

/** @brief The C++ default controls. */
DATAMUNGE_C_API datamunge_optim_ProximalGradientOptions datamunge_optim_ProximalGradientOptions_default(void);

/** @brief Runs x <- prox(x - step * gradient(x), step) from @p coordinates, in place.
 *
 *  Stops when the Euclidean displacement of an update is at most the tolerance.
 *  @param options Controls.  @param function The objective (non-NULL callbacks).
 *  @param coordinates Start point, overwritten with the final point.  @param n Dimension.
 *  @param value Receives the objective at the final point.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("ProximalGradient: step_size must be
 *          positive"); DATAMUNGE_NO_MEMORY; or a callback's failure. */
DATAMUNGE_C_API datamunge_status datamunge_optim_ProximalGradient_optimize(
    const datamunge_optim_ProximalGradientOptions* options, const datamunge_optim_ProximalFunction* function,
    double* coordinates, size_t n, double* value);

DATAMUNGE_C_END

#endif /* DATAMUNGE_OPTIM_PROXIMAL_GRADIENT_H */
