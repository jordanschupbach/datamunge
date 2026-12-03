/** @file lowess.h
 *  @brief R's `lowess()` scatterplot smoother (Cleveland's robust locally weighted regression).
 *
 *  C++: datamunge/stats/lowess.hpp wraps this API.
 *
 *  Reference: W. S. Cleveland (1979), Robust locally weighted regression and smoothing
 *  scatterplots, JASA 74, 829-836.
 */
#ifndef DATAMUNGE_STATS_LOWESS_H
#define DATAMUNGE_STATS_LOWESS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Lowess smooth of (x, y), as R's lowess(x, y, f, iter, delta).
 *  @param x Predictors.  @param y Responses.  @param n Number of points.
 *  @param f Smoother span (C++ default 2/3), positive.  @param iter Robustifying iterations (default 3).
 *  @param delta Interpolation distance; negative selects 1% of the range (default -1).
 *  @param x_sorted Receives the @p n predictors in stable ascending order (caller buffer).
 *  @param y_smooth Receives the smoothed values at x_sorted (caller buffer).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("lowess: f must be positive") or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_lowess(const double* x, const double* y, size_t n, double f, int iter,
                                                        double delta, double* x_sorted, double* y_smooth);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_LOWESS_H */
