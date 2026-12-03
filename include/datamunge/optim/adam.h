/** @file adam.h
 *  @brief Adam (Kingma and Ba 2015): bias-corrected first and second moments.
 *
 *  C++: datamunge/optim/adam.hpp (Adam) wraps this API.
 */
#ifndef DATAMUNGE_OPTIM_ADAM_H
#define DATAMUNGE_OPTIM_ADAM_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/optim/function_types.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Controls of Adam (C++ AdamOptions). */
typedef struct datamunge_optim_AdamOptions {
  double step_size;      /**< Learning rate. Default 0.001. */
  double beta1;          /**< First-moment decay. Default 0.9. */
  double beta2;          /**< Second-moment decay. Default 0.999. */
  double epsilon;        /**< Denominator offset added to sqrt(vhat). Default 1e-8. */
  size_t max_iterations; /**< Maximum iterations. Default 10000. */
  double tolerance; /**< Stops when the pre-update gradient norm or the value change is below it.
                       Default 1e-8. */
} datamunge_optim_AdamOptions;

/** @brief The documented defaults of datamunge_optim_AdamOptions. */
DATAMUNGE_C_API datamunge_optim_AdamOptions datamunge_optim_AdamOptions_default(void);

/** @brief Minimizes @p function from @p coordinates, which are updated in place.
 *  @param options Controls.  @param function Objective callbacks (C++ DifferentiableFunction).
 *  @param coordinates Start, overwritten with the returned point.  @param n Dimension.
 *  @param value Receives the objective at the returned point.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT for a gradient shorter than n
 *          (controls are unchecked, as in C++); DATAMUNGE_NO_MEMORY; or a callback's status (the
 *          coordinates then hold the partial state). */
DATAMUNGE_C_API datamunge_status datamunge_optim_Adam_optimize(
    const datamunge_optim_AdamOptions*            options,
    const datamunge_optim_DifferentiableFunction* function,
    double*                                       coordinates,
    size_t                                        n,
    double*                                       value);

DATAMUNGE_C_END

#endif /* DATAMUNGE_OPTIM_ADAM_H */
