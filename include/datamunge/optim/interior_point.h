/** @file interior_point.h
 *  @brief Log-barrier interior-point descent for inequality constraints over C callbacks.
 *
 *  C++: datamunge/optim/interior_point.hpp (class InteriorPoint) wraps this API.
 */
#ifndef DATAMUNGE_OPTIM_INTERIOR_POINT_H
#define DATAMUNGE_OPTIM_INTERIOR_POINT_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/optim/function_types.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief InteriorPoint controls (the C++ InteriorPointOptions, same defaults). */
typedef struct datamunge_optim_InteriorPointOptions {
  double step_size;            /**< Initial barrier-gradient step (C++ default 0.01). */
  double initial_barrier;      /**< Starting barrier weight mu (default 1.0). */
  double barrier_decay;        /**< mu multiplier per outer stage (default 0.1). */
  size_t max_outer_iterations; /**< Outer barrier stages (default 20). */
  size_t inner_iterations;     /**< Gradient steps per stage (default 200). */
} datamunge_optim_InteriorPointOptions;

/** @brief The C++ default controls. */
DATAMUNGE_C_API datamunge_optim_InteriorPointOptions datamunge_optim_InteriorPointOptions_default(void);

/** @brief Minimizes f - mu sum log(-g) by feasibility-preserving halving gradient steps.
 *
 *  @param options Controls.  @param function The objective (non-NULL callbacks).
 *  @param coordinates Strictly feasible start point, overwritten with the final point.
 *  @param n Dimension.  @param value Receives the objective at the final point.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("InteriorPoint: starting point must be
 *          strictly feasible"); DATAMUNGE_RUNTIME_ERROR ("InteriorPoint: unable to find
 *          feasible step" once the step falls below 1e-15); DATAMUNGE_NO_MEMORY; or a
 *          callback's failure. */
DATAMUNGE_C_API datamunge_status datamunge_optim_InteriorPoint_optimize(
    const datamunge_optim_InteriorPointOptions* options, const datamunge_optim_InequalityConstrainedFunction* function,
    double* coordinates, size_t n, double* value);

DATAMUNGE_C_END

#endif /* DATAMUNGE_OPTIM_INTERIOR_POINT_H */
