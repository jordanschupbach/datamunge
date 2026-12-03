/** @file extreme_detail.h
 *  @brief Private numerical helpers of the extreme-value fitters (GEV, GPD): central-difference
 *         derivatives and a damped Newton-Raphson maximizer.
 *  Library-internal (not installed). C++: extreme_detail.hpp wraps it.
 */
#ifndef DATAMUNGE_STATS_EXTREME_DETAIL_H
#define DATAMUNGE_STATS_EXTREME_DETAIL_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief A log likelihood in @p k free coordinates: stores f(@p p) in @p value. */
typedef struct datamunge_stats_ExtremeObjective {
  /** @brief Evaluates the objective; a non-OK status aborts the caller. */
  datamunge_status (*evaluate)(void* user, const double* p, size_t k, double* value);
  void* user; /**< Passed to evaluate. */
} datamunge_stats_ExtremeObjective;

/** @brief Central-difference gradient @p g (k values) and Hessian @p h (k x k row-major) of the
 *         objective at @p p (steps 1e-4 max(1, |p_i|)); the gradient is refined with steps
 *         1e-6 max(1, |p_i|) where both evaluations are finite.
 *  @return DATAMUNGE_OK, DATAMUNGE_NO_MEMORY or the first error of the objective. */
DATAMUNGE_C_API datamunge_status datamunge_stats_extreme_derivatives(const datamunge_stats_ExtremeObjective* f,
                                                                    const double* p, size_t k, double* g, double* h);

/** @brief Newton-Raphson maximization of the objective from @p p (k values, updated), with step
 *         halving and a gradient-ascent fallback where the Hessian is not negative definite.
 *  @param it         Output iteration count (untouched when the start is not finite).
 *  @param converged  Output: nonzero when the Newton step fell below @p tol.
 *  @return DATAMUNGE_OK, DATAMUNGE_NO_MEMORY or the first error of the objective. */
DATAMUNGE_C_API datamunge_status datamunge_stats_extreme_newton(const datamunge_stats_ExtremeObjective* f, double* p,
                                                               size_t k, size_t max_it, double tol, size_t* it,
                                                               int* converged);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_EXTREME_DETAIL_H */
