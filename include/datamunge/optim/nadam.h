/** @file nadam.h
 *  @brief Nadam (Adam with a Nesterov look-ahead first moment) over C gradient callbacks.
 *
 *  C++: datamunge/optim/nadam.hpp (class Nadam) wraps this API.
 */
#ifndef DATAMUNGE_OPTIM_NADAM_H
#define DATAMUNGE_OPTIM_NADAM_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/optim/function_types.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Nadam controls (the C++ NadamOptions, same defaults). */
typedef struct datamunge_optim_NadamOptions {
  double step_size;      /**< Positive learning rate (C++ default 0.001). */
  double beta1;          /**< First-moment decay in [0, 1) (default 0.9). */
  double beta2;          /**< Second-moment decay in [0, 1) (default 0.999). */
  double epsilon;        /**< Positive denominator offset (default 1e-8). */
  size_t max_iterations; /**< Maximum updates (default 10000). */
  double tolerance;      /**< Non-negative gradient-norm stop (default 1e-8). */
} datamunge_optim_NadamOptions;

/** @brief The C++ default controls. */
DATAMUNGE_C_API datamunge_optim_NadamOptions datamunge_optim_NadamOptions_default(void);

/** @brief Runs Nadam from @p coordinates, updating them in place.
 *
 *  Bias-corrected moments, Nesterov first moment; stops when the gradient norm of the last
 *  update is at most the tolerance.
 *  @param options Controls.  @param function The objective (non-NULL callbacks).
 *  @param coordinates Start point, overwritten with the final point.  @param n Dimension.
 *  @param value Receives the objective at the final point.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Nadam: step_size must be positive",
 *          "Nadam: beta1 must be in [0, 1)", "Nadam: beta2 must be in [0, 1)",
 *          "Nadam: epsilon must be positive", "Nadam: tolerance must be non-negative");
 *          DATAMUNGE_NO_MEMORY; or a callback's failure. */
DATAMUNGE_C_API datamunge_status datamunge_optim_Nadam_optimize(const datamunge_optim_NadamOptions* options,
                                                                const datamunge_optim_DifferentiableFunction* function,
                                                                double* coordinates, size_t n, double* value);

DATAMUNGE_C_END

#endif /* DATAMUNGE_OPTIM_NADAM_H */
