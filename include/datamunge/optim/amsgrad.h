/** @file amsgrad.h
 *  @brief AMSGrad (Reddi et al. 2018): Adam with a running maximum second moment.
 *
 *  C++: datamunge/optim/amsgrad.hpp (AMSGrad) wraps this API.
 */
#ifndef DATAMUNGE_OPTIM_AMSGRAD_H
#define DATAMUNGE_OPTIM_AMSGRAD_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/optim/function_types.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Controls of AMSGrad (C++ AMSGradOptions). */
typedef struct datamunge_optim_AMSGradOptions {
  double step_size;      /**< Positive learning rate. Default 0.001. */
  double beta1;          /**< First-moment decay in [0, 1). Default 0.9. */
  double beta2;          /**< Second-moment decay in [0, 1). Default 0.999. */
  double epsilon;        /**< Positive offset. Default 1e-8. */
  size_t max_iterations; /**< Maximum iterations. Default 10000. */
  double tolerance;      /**< Non-negative gradient-norm threshold. Default 1e-8. */
} datamunge_optim_AMSGradOptions;

/** @brief The documented defaults of datamunge_optim_AMSGradOptions. */
DATAMUNGE_C_API datamunge_optim_AMSGradOptions datamunge_optim_AMSGradOptions_default(void);

/** @brief Minimizes @p function from @p coordinates, which are updated in place.
 *  @param options Controls.  @param function Objective callbacks (C++ DifferentiableFunction).
 *  @param coordinates Start, overwritten with the returned point.  @param n Dimension.
 *  @param value Receives the objective at the returned point.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT for invalid controls ("AMSGrad: step_size must
 * be positive", "AMSGrad: beta1 must be in [0, 1)", "AMSGrad: beta2 must be in [0, 1)", "AMSGrad:
 * epsilon must be positive", "AMSGrad: tolerance must be non-negative") or a gradient shorter than
 * n; DATAMUNGE_NO_MEMORY; or a callback's status (the coordinates then hold the partial state). */
DATAMUNGE_C_API datamunge_status datamunge_optim_AMSGrad_optimize(
    const datamunge_optim_AMSGradOptions*         options,
    const datamunge_optim_DifferentiableFunction* function,
    double*                                       coordinates,
    size_t                                        n,
    double*                                       value);

DATAMUNGE_C_END

#endif /* DATAMUNGE_OPTIM_AMSGRAD_H */
