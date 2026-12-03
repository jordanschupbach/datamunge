/** @file nesterov_accelerated_gradient.h
 *  @brief Nesterov accelerated gradient (look-ahead momentum descent) over C gradient callbacks.
 *
 *  C++: datamunge/optim/nesterov_accelerated_gradient.hpp (class NesterovAcceleratedGradient) wraps this API.
 */
#ifndef DATAMUNGE_OPTIM_NESTEROV_ACCELERATED_GRADIENT_H
#define DATAMUNGE_OPTIM_NESTEROV_ACCELERATED_GRADIENT_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/optim/function_types.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief NesterovAcceleratedGradient controls (the C++ NesterovAcceleratedGradientOptions, same defaults). */
typedef struct datamunge_optim_NesterovAcceleratedGradientOptions {
  double step_size;       /**< Positive learning rate (C++ default 0.01). */
  double momentum;        /**< Momentum in [0, 1) (default 0.9). */
  size_t max_iterations;  /**< Maximum updates (default 10000). */
  double tolerance;       /**< Non-negative look-ahead gradient-norm stop (default 1e-8). */
} datamunge_optim_NesterovAcceleratedGradientOptions;

/** @brief The C++ default controls. */
DATAMUNGE_C_API datamunge_optim_NesterovAcceleratedGradientOptions datamunge_optim_NesterovAcceleratedGradientOptions_default(void);

/** @brief Runs NesterovAcceleratedGradient from @p coordinates, updating them in place.
 *
 *  Gradient at the look-ahead point x + momentum (x - previous); stops when its norm is at most
 *  the tolerance.
 *  @param options Controls.  @param function The objective (non-NULL callbacks).
 *  @param coordinates Start point, overwritten with the final point.  @param n Dimension.
 *  @param value Receives the objective at the final point.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("NesterovAcceleratedGradient: step_size must be positive",
 *          "NesterovAcceleratedGradient: momentum must be in [0, 1)",
 *          "NesterovAcceleratedGradient: tolerance must be non-negative");
 *          DATAMUNGE_NO_MEMORY; or a callback's failure. */
DATAMUNGE_C_API datamunge_status datamunge_optim_NesterovAcceleratedGradient_optimize(const datamunge_optim_NesterovAcceleratedGradientOptions* options,
    const datamunge_optim_DifferentiableFunction* function, double* coordinates, size_t n, double* value);

DATAMUNGE_C_END

#endif /* DATAMUNGE_OPTIM_NESTEROV_ACCELERATED_GRADIENT_H */
