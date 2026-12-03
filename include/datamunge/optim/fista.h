/** @file fista.h
 *  @brief FISTA (Beck and Teboulle 2009): accelerated proximal gradient.
 *
 *  C++: datamunge/optim/fista.hpp (FISTA) wraps this API.
 */
#ifndef DATAMUNGE_OPTIM_FISTA_H
#define DATAMUNGE_OPTIM_FISTA_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/optim/function_types.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Controls of FISTA (C++ FISTAOptions). */
typedef struct datamunge_optim_FISTAOptions {
  double step_size;      /**< Positive step. Default 0.01. */
  size_t max_iterations; /**< Maximum iterations. Default 10000. */
  double tolerance;      /**< Iterate-change threshold. Default 1e-8. */
} datamunge_optim_FISTAOptions;

/** @brief The documented defaults of datamunge_optim_FISTAOptions. */
DATAMUNGE_C_API datamunge_optim_FISTAOptions datamunge_optim_FISTAOptions_default(void);

/** @brief Minimizes @p function from @p coordinates, which are updated in place.
 *  @param options Controls.  @param function Objective callbacks (C++ ProximalFunction).
 *  @param coordinates Start, overwritten with the returned point.  @param n Dimension.
 *  @param value Receives the objective at the returned point.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT for invalid controls ("FISTA: step_size must be
 * positive") or a gradient shorter than n; DATAMUNGE_NO_MEMORY; or a callback's status (the
 *          coordinates then hold the partial state). */
DATAMUNGE_C_API datamunge_status datamunge_optim_FISTA_optimize(
    const datamunge_optim_FISTAOptions*     options,
    const datamunge_optim_ProximalFunction* function,
    double*                                 coordinates,
    size_t                                  n,
    double*                                 value);

DATAMUNGE_C_END

#endif /* DATAMUNGE_OPTIM_FISTA_H */
