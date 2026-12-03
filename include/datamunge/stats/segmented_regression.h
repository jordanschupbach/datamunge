/** @file segmented_regression.h
 *  @brief Continuous piecewise-linear (broken-stick) regression with unknown breakpoints, found by
 *         exact coordinate searches of the hinge least-squares criterion, with profile-likelihood
 *         breakpoint intervals.
 *
 *  C++: datamunge/stats/segmented_regression.hpp wraps this API.
 */
#ifndef DATAMUNGE_STATS_SEGMENTED_REGRESSION_H
#define DATAMUNGE_STATS_SEGMENTED_REGRESSION_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <datamunge/stats/profile_likelihood.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Search controls (C++ SegmentedRegressionOptions). */
typedef struct datamunge_stats_SegmentedRegressionOptions {
  size_t breakpoints;          /**< Number of unknown breakpoints (default 1). */
  size_t minimum_segment_size; /**< Minimum distinct predictor values per closed segment (default 2). */
  size_t starts;               /**< Deterministic starts in a joint search (default 5). */
  size_t max_sweeps;           /**< Coordinate sweeps per start (default 100). */
  double tolerance;            /**< Tolerance relative to the predictor range (default 1e-8). */
  int profile_intervals;       /**< Nonzero to compute breakpoint intervals (default 1). */
  double confidence_level;     /**< Interval confidence level (default 0.95). */
} datamunge_stats_SegmentedRegressionOptions;

/** @brief Fit (C++ SegmentedRegressionResult); arrays are library-allocated, released by _clear(). */
typedef struct datamunge_stats_SegmentedRegressionResult {
  double origin;               /**< Smallest observed predictor. */
  double value_at_origin;      /**< Fitted mean at origin. */
  size_t breakpoint_count;     /**< Number of breakpoints k. */
  double* breakpoints;         /**< k knots in increasing order. */
  double* slopes;              /**< k + 1 segment slopes, left to right. */
  size_t n;                    /**< Number of observations. */
  double* fitted;              /**< Fitted mean in input row order. */
  double residual_sum_squares; /**< Ordinary residual sum of squares. */
  int converged;               /**< The selected joint search reached tolerance. */
  size_t interval_count;       /**< k when profiled, else 0. */
  datamunge_stats_ProfileLikelihoodInterval* intervals; /**< Breakpoint intervals. */
} datamunge_stats_SegmentedRegressionResult;

/** @brief Default options. */
DATAMUNGE_C_API datamunge_stats_SegmentedRegressionOptions datamunge_stats_SegmentedRegressionOptions_default(void);
/** @brief Releases the result arrays (NULL-safe). */
DATAMUNGE_C_API void datamunge_stats_SegmentedRegressionResult_clear(datamunge_stats_SegmentedRegressionResult* r);

/** @brief Fits a continuous segmented regression.
 *  @param predictor n finite predictors (n >= 5, positive range).
 *  @param response n finite responses.
 *  @param options Controls, or NULL for the defaults.
 *  @param out Receives the fit.
 *  @return DATAMUNGE_OK, INVALID_ARGUMENT, DOMAIN_ERROR (no residual dispersion for profiling),
 *          RUNTIME_ERROR (lost rank or nonconvergent nuisance fit), OVERFLOW or NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_segmented_regression(
    datamunge_cvec_f64 predictor, datamunge_cvec_f64 response,
    const datamunge_stats_SegmentedRegressionOptions* options, datamunge_stats_SegmentedRegressionResult* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_SEGMENTED_REGRESSION_H */
