/** @file adagrad.h
 *  @brief AdaGrad (Duchi et al. 2011): steps scaled by accumulated squared gradients.
 *
 *  C++: datamunge/optim/adagrad.hpp (AdaGrad) wraps this API.
 */
#ifndef DATAMUNGE_OPTIM_ADAGRAD_H
#define DATAMUNGE_OPTIM_ADAGRAD_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/optim/function_types.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Controls of AdaGrad (C++ AdaGradOptions). */
typedef struct datamunge_optim_AdaGradOptions {
  double step_size;      /**< Positive learning rate. Default 0.01. */
  double epsilon;        /**< Positive offset. Default 1e-8. */
  size_t max_iterations; /**< Maximum iterations. Default 10000. */
  double tolerance;      /**< Non-negative gradient-norm threshold. Default 1e-8. */
} datamunge_optim_AdaGradOptions;

/** @brief The documented defaults of datamunge_optim_AdaGradOptions. */
DATAMUNGE_C_API datamunge_optim_AdaGradOptions datamunge_optim_AdaGradOptions_default(void);

/** @brief Minimizes @p function from @p coordinates, which are updated in place.
 *  @param options Controls.  @param function Objective callbacks (C++ DifferentiableFunction).
 *  @param coordinates Start, overwritten with the returned point.  @param n Dimension.
 *  @param value Receives the objective at the returned point.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT for invalid controls ("AdaGrad: step_size must
 * be positive", "AdaGrad: epsilon must be positive", "AdaGrad: tolerance must be non-negative") or
 * a gradient shorter than n; DATAMUNGE_NO_MEMORY; or a callback's status (the coordinates then hold
 * the partial state). */
DATAMUNGE_C_API datamunge_status datamunge_optim_AdaGrad_optimize(
    const datamunge_optim_AdaGradOptions*         options,
    const datamunge_optim_DifferentiableFunction* function,
    double*                                       coordinates,
    size_t                                        n,
    double*                                       value);

DATAMUNGE_C_END

#endif /* DATAMUNGE_OPTIM_ADAGRAD_H */
