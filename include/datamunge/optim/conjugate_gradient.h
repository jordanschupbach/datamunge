/** @file conjugate_gradient.h
 *  @brief Nonlinear conjugate gradient (Polak-Ribiere+, periodic restart) with Armijo backtracking.
 *
 *  C++: datamunge/optim/conjugate_gradient.hpp (ConjugateGradient) wraps this API.
 */
#ifndef DATAMUNGE_OPTIM_CONJUGATE_GRADIENT_H
#define DATAMUNGE_OPTIM_CONJUGATE_GRADIENT_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/optim/function_types.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Controls of ConjugateGradient (C++ ConjugateGradientOptions). */
typedef struct datamunge_optim_ConjugateGradientOptions {
  size_t max_iterations;         /**< Maximum iterations. Default 1000. */
  double tolerance;              /**< Non-negative gradient-norm threshold. Default 1e-8. */
  double armijo_c1;              /**< Sufficient-decrease constant in (0, 1). Default 1e-4. */
  double backtracking_factor;    /**< Step shrink factor in (0, 1). Default 0.5. */
  size_t max_line_search_trials; /**< Trials per line search. Default 30. */
} datamunge_optim_ConjugateGradientOptions;

/** @brief The documented defaults of datamunge_optim_ConjugateGradientOptions. */
DATAMUNGE_C_API datamunge_optim_ConjugateGradientOptions
datamunge_optim_ConjugateGradientOptions_default(void);

/** @brief Minimizes @p function from @p coordinates, which are updated in place.
 *  @param options Controls.  @param function Objective callbacks (C++ DifferentiableFunction).
 *  @param coordinates Start, overwritten with the returned point.  @param n Dimension.
 *  @param value Receives the objective at the returned point.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT for invalid controls ("ConjugateGradient:
 * tolerance must be non-negative", "ConjugateGradient: armijo_c1 must be in (0, 1)",
 * "ConjugateGradient: backtracking_factor must be in (0, 1)") or a gradient shorter than n;
 * DATAMUNGE_NO_MEMORY; or a callback's status (the coordinates then hold the partial state). */
DATAMUNGE_C_API datamunge_status datamunge_optim_ConjugateGradient_optimize(
    const datamunge_optim_ConjugateGradientOptions* options,
    const datamunge_optim_DifferentiableFunction*   function,
    double*                                         coordinates,
    size_t                                          n,
    double*                                         value);

DATAMUNGE_C_END

#endif /* DATAMUNGE_OPTIM_CONJUGATE_GRADIENT_H */
