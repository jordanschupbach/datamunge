/** @file gradient_descent.h
 *  @brief Fixed-step gradient descent with optional heavy-ball momentum.
 *
 *  C++: datamunge/optim/gradient_descent.hpp (GradientDescent) wraps this API.
 */
#ifndef DATAMUNGE_OPTIM_GRADIENT_DESCENT_H
#define DATAMUNGE_OPTIM_GRADIENT_DESCENT_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/optim/function_types.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Controls of GradientDescent (C++ GradientDescentOptions). */
typedef struct datamunge_optim_GradientDescentOptions {
  double step_size;      /**< Learning rate. Default 0.01. */
  double momentum;       /**< Velocity decay. Default 0.0. */
  size_t max_iterations; /**< Maximum iterations. Default 10000. */
  double
      tolerance; /**< Stops when the gradient norm or the value change is below it. Default 1e-8. */
} datamunge_optim_GradientDescentOptions;

/** @brief The documented defaults of datamunge_optim_GradientDescentOptions. */
DATAMUNGE_C_API datamunge_optim_GradientDescentOptions
datamunge_optim_GradientDescentOptions_default(void);

/** @brief Minimizes @p function from @p coordinates, which are updated in place.
 *  @param options Controls.  @param function Objective callbacks (C++ DifferentiableFunction).
 *  @param coordinates Start, overwritten with the returned point.  @param n Dimension.
 *  @param value Receives the objective at the returned point.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT for a gradient shorter than n
 *          (controls are unchecked, as in C++); DATAMUNGE_NO_MEMORY; or a callback's status (the
 *          coordinates then hold the partial state). */
DATAMUNGE_C_API datamunge_status datamunge_optim_GradientDescent_optimize(
    const datamunge_optim_GradientDescentOptions* options,
    const datamunge_optim_DifferentiableFunction* function,
    double*                                       coordinates,
    size_t                                        n,
    double*                                       value);

DATAMUNGE_C_END

#endif /* DATAMUNGE_OPTIM_GRADIENT_DESCENT_H */
