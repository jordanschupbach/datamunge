/** @file coordinate_descent.h
 *  @brief Cyclic coordinate descent with an Armijo backtracking step per coordinate.
 *
 *  C++: datamunge/optim/coordinate_descent.hpp (CoordinateDescent) wraps this API.
 */
#ifndef DATAMUNGE_OPTIM_COORDINATE_DESCENT_H
#define DATAMUNGE_OPTIM_COORDINATE_DESCENT_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/optim/function_types.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Controls of CoordinateDescent (C++ CoordinateDescentOptions). */
typedef struct datamunge_optim_CoordinateDescentOptions {
  double step_size;              /**< Positive initial step. Default 1.0. */
  size_t max_iterations;         /**< Maximum epochs. Default 1000. */
  double tolerance;              /**< Non-negative partial/gradient threshold. Default 1e-8. */
  double armijo_c1;              /**< Sufficient-decrease constant in (0, 1). Default 1e-4. */
  double backtracking_factor;    /**< Step shrink factor in (0, 1). Default 0.5. */
  size_t max_line_search_trials; /**< Trials per coordinate. Default 30. */
} datamunge_optim_CoordinateDescentOptions;

/** @brief The documented defaults of datamunge_optim_CoordinateDescentOptions. */
DATAMUNGE_C_API datamunge_optim_CoordinateDescentOptions
datamunge_optim_CoordinateDescentOptions_default(void);

/** @brief Minimizes @p function from @p coordinates, which are updated in place.
 *  @param options Controls.  @param function Objective callbacks (C++ DifferentiableFunction).
 *  @param coordinates Start, overwritten with the returned point.  @param n Dimension.
 *  @param value Receives the objective at the returned point.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT for invalid controls ("CoordinateDescent:
 * step_size must be positive", "CoordinateDescent: tolerance must be non-negative",
 * "CoordinateDescent: armijo_c1 must be in (0, 1)", "CoordinateDescent: backtracking_factor must be
 * in (0, 1)") or a gradient shorter than n; DATAMUNGE_NO_MEMORY; or a callback's status (the
 *          coordinates then hold the partial state). */
DATAMUNGE_C_API datamunge_status datamunge_optim_CoordinateDescent_optimize(
    const datamunge_optim_CoordinateDescentOptions* options,
    const datamunge_optim_DifferentiableFunction*   function,
    double*                                         coordinates,
    size_t                                          n,
    double*                                         value);

DATAMUNGE_C_END

#endif /* DATAMUNGE_OPTIM_COORDINATE_DESCENT_H */
