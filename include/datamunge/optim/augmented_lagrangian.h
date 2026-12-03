/** @file augmented_lagrangian.h
 *  @brief Augmented Lagrangian method: normalized gradient steps on L(x) + lambda.c + rho/2 |c|^2,
 * multiplier updates and penalty doubling.
 *
 *  C++: datamunge/optim/augmented_lagrangian.hpp (AugmentedLagrangian) wraps this API.
 */
#ifndef DATAMUNGE_OPTIM_AUGMENTED_LAGRANGIAN_H
#define DATAMUNGE_OPTIM_AUGMENTED_LAGRANGIAN_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/optim/function_types.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Controls of AugmentedLagrangian (C++ AugmentedLagrangianOptions). */
typedef struct datamunge_optim_AugmentedLagrangianOptions {
  double step_size;            /**< Positive inner step. Default 0.01. */
  double initial_penalty;      /**< Positive initial penalty rho. Default 1.0. */
  size_t max_outer_iterations; /**< Maximum multiplier updates. Default 50. */
  size_t inner_iterations;     /**< Gradient steps per outer iteration. Default 200. */
  double tolerance;            /**< Constraint-norm threshold. Default 1e-8. */
} datamunge_optim_AugmentedLagrangianOptions;

/** @brief The documented defaults of datamunge_optim_AugmentedLagrangianOptions. */
DATAMUNGE_C_API datamunge_optim_AugmentedLagrangianOptions
datamunge_optim_AugmentedLagrangianOptions_default(void);

/** @brief Minimizes @p function from @p coordinates, which are updated in place.
 *  @param options Controls.  @param function Objective callbacks (C++ EqualityConstrainedFunction).
 *  @param coordinates Start, overwritten with the returned point.  @param n Dimension.
 *  @param value Receives the objective at the returned point.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT for invalid controls ("AugmentedLagrangian:
 * positive step_size and penalty required"; DATAMUNGE_INVALID_ARGUMENT when the Jacobian has fewer
 * rows than constraints ("AugmentedLagrangian: constraint_jacobian returned <r> rows for <m>
 * constraints")) or a gradient shorter than n; DATAMUNGE_NO_MEMORY; or a callback's status (the
 *          coordinates then hold the partial state). */
DATAMUNGE_C_API datamunge_status datamunge_optim_AugmentedLagrangian_optimize(
    const datamunge_optim_AugmentedLagrangianOptions*  options,
    const datamunge_optim_EqualityConstrainedFunction* function,
    double*                                            coordinates,
    size_t                                             n,
    double*                                            value);

DATAMUNGE_C_END

#endif /* DATAMUNGE_OPTIM_AUGMENTED_LAGRANGIAN_H */
