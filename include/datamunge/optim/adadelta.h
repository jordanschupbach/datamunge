/** @file adadelta.h
 *  @brief AdaDelta (Zeiler 2012): unit-corrected adaptive steps.
 *
 *  C++: datamunge/optim/adadelta.hpp (AdaDelta) wraps this API.
 */
#ifndef DATAMUNGE_OPTIM_ADADELTA_H
#define DATAMUNGE_OPTIM_ADADELTA_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/optim/function_types.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Controls of AdaDelta (C++ AdaDeltaOptions). */
typedef struct datamunge_optim_AdaDeltaOptions {
  double decay_rate;     /**< Decay in [0, 1). Default 0.95. */
  double epsilon;        /**< Positive offset. Default 1e-6. */
  size_t max_iterations; /**< Maximum iterations. Default 10000. */
  double tolerance;      /**< Non-negative gradient-norm threshold. Default 1e-8. */
} datamunge_optim_AdaDeltaOptions;

/** @brief The documented defaults of datamunge_optim_AdaDeltaOptions. */
DATAMUNGE_C_API datamunge_optim_AdaDeltaOptions datamunge_optim_AdaDeltaOptions_default(void);

/** @brief Minimizes @p function from @p coordinates, which are updated in place.
 *  @param options Controls.  @param function Objective callbacks (C++ DifferentiableFunction).
 *  @param coordinates Start, overwritten with the returned point.  @param n Dimension.
 *  @param value Receives the objective at the returned point.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT for invalid controls ("AdaDelta: decay_rate
 * must be in [0, 1)", "AdaDelta: epsilon must be positive", "AdaDelta: tolerance must be
 * non-negative") or a gradient shorter than n; DATAMUNGE_NO_MEMORY; or a callback's status (the
 *          coordinates then hold the partial state). */
DATAMUNGE_C_API datamunge_status datamunge_optim_AdaDelta_optimize(
    const datamunge_optim_AdaDeltaOptions*        options,
    const datamunge_optim_DifferentiableFunction* function,
    double*                                       coordinates,
    size_t                                        n,
    double*                                       value);

DATAMUNGE_C_END

#endif /* DATAMUNGE_OPTIM_ADADELTA_H */
