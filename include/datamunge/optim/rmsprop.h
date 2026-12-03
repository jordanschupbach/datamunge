/** @file rmsprop.h
 *  @brief RMSProp (scaled gradient descent with a decaying mean of squared gradients) over C gradient callbacks.
 *
 *  C++: datamunge/optim/rmsprop.hpp (class RMSProp) wraps this API.
 */
#ifndef DATAMUNGE_OPTIM_RMSPROP_H
#define DATAMUNGE_OPTIM_RMSPROP_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/optim/function_types.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief RMSProp controls (the C++ RMSPropOptions, same defaults). */
typedef struct datamunge_optim_RMSPropOptions {
  double step_size;       /**< Positive learning rate (C++ default 0.001). */
  double decay_rate;      /**< Squared-history decay in [0, 1) (default 0.9). */
  double epsilon;         /**< Positive denominator offset (default 1e-8). */
  size_t max_iterations;  /**< Maximum updates (default 10000). */
  double tolerance;       /**< Non-negative gradient-norm stop (default 1e-8). */
} datamunge_optim_RMSPropOptions;

/** @brief The C++ default controls. */
DATAMUNGE_C_API datamunge_optim_RMSPropOptions datamunge_optim_RMSPropOptions_default(void);

/** @brief Runs RMSProp from @p coordinates, updating them in place.
 *
 *  Stops when the norm of the gradient used by the last update is at most the tolerance.
 *  @param options Controls.  @param function The objective (non-NULL callbacks).
 *  @param coordinates Start point, overwritten with the final point.  @param n Dimension.
 *  @param value Receives the objective at the final point.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("RMSProp: step_size must be positive",
 *          "RMSProp: decay_rate must be in [0, 1)",
 *          "RMSProp: epsilon must be positive",
 *          "RMSProp: tolerance must be non-negative");
 *          DATAMUNGE_NO_MEMORY; or a callback's failure. */
DATAMUNGE_C_API datamunge_status datamunge_optim_RMSProp_optimize(const datamunge_optim_RMSPropOptions* options,
    const datamunge_optim_DifferentiableFunction* function, double* coordinates, size_t n, double* value);

DATAMUNGE_C_END

#endif /* DATAMUNGE_OPTIM_RMSPROP_H */
