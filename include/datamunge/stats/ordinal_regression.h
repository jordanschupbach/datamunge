/** @file ordinal_regression.h
 *  @brief Proportional-odds (cumulative logit) ordinal regression with a score test of the
 *         parallel-slopes assumption.
 *
 *  C++: datamunge/stats/ordinal_regression.hpp wraps this API.
 *
 *  Reference: P. McCullagh (1980), Regression models for ordinal data, JRSS B 42, 109-142;
 *  B. Peterson and F. E. Harrell (1990), Partial proportional odds models for ordinal response
 *  variables, Applied Statistics 39, 205-217.
 */
#ifndef DATAMUNGE_STATS_ORDINAL_REGRESSION_H
#define DATAMUNGE_STATS_ORDINAL_REGRESSION_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Stopping diagnostic (C++ OrdinalRegressionStatus). */
typedef enum datamunge_stats_OrdinalRegressionStatus {
  DATAMUNGE_STATS_ORDINAL_REGRESSION_CONVERGED = 0,        /**< The change met tolerance. */
  DATAMUNGE_STATS_ORDINAL_REGRESSION_ITERATION_LIMIT = 1,  /**< All updates used. */
  DATAMUNGE_STATS_ORDINAL_REGRESSION_SEPARATED = 2,        /**< A likelihood recession direction. */
  DATAMUNGE_STATS_ORDINAL_REGRESSION_NUMERICAL_FAILURE = 3 /**< Information lost rank or the search stalled. */
} datamunge_stats_OrdinalRegressionStatus;

/** @brief Fit options (C++ OrdinalRegressionOptions). */
typedef struct datamunge_stats_OrdinalRegressionOptions {
  const double* weights;    /**< Case weights (NULL / 0 for unit weights). */
  size_t weights_size;      /**< Number of weights. */
  size_t max_iterations;    /**< Maximum accepted Newton updates (default 100). */
  double tolerance;         /**< Tolerance in cumulative log odds, in (0, 1) (default 1e-8). */
  int test_parallel_slopes; /**< Nonzero to compute the score test (default 1). */
} datamunge_stats_OrdinalRegressionOptions;

/** @brief Parallel-slopes score test (C++ ParallelSlopesTest). */
typedef struct datamunge_stats_ParallelSlopesTest {
  double statistic;          /**< Efficient score quadratic form. */
  size_t degrees_of_freedom; /**< Added slope parameters. */
  double p_value;            /**< Upper chi-square tail. */
} datamunge_stats_ParallelSlopesTest;

/** @brief Fit (C++ OrdinalRegressionResult). Arrays are library-allocated; release them with
 *         datamunge_stats_OrdinalRegressionResult_clear(). */
typedef struct datamunge_stats_OrdinalRegressionResult {
  int64_t* levels;               /**< Increasing outcome labels (t + 1). */
  size_t level_count;            /**< Number of levels. */
  double* cutpoints;             /**< t increasing thresholds. */
  double* coefficients;          /**< p common slopes. */
  size_t p;                      /**< Number of slopes. */
  double* covariance;            /**< (t + p) x (t + p) row-major, NULL unless converged. */
  double* fitted_probabilities;  /**< n x level_count row-major. */
  size_t n;                      /**< Rows. */
  double log_likelihood;         /**< Weighted log likelihood. */
  size_t iterations;             /**< Accepted updates. */
  datamunge_stats_OrdinalRegressionStatus status; /**< Diagnostic. */
  int has_parallel_slopes;       /**< Whether parallel_slopes is set. */
  datamunge_stats_ParallelSlopesTest parallel_slopes; /**< Score test. */
} datamunge_stats_OrdinalRegressionResult;

/** @brief The default options. */
DATAMUNGE_C_API datamunge_stats_OrdinalRegressionOptions datamunge_stats_OrdinalRegressionOptions_default(void);

/** @brief Releases the arrays of @p result and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_stats_OrdinalRegressionResult_clear(datamunge_stats_OrdinalRegressionResult* result);

/** @brief Category probabilities (design.rows x level_count, row-major, into @p out).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("ordinal_regression: invalid prediction design or
 *          fitted parameters"); DATAMUNGE_OVERFLOW ("ordinal_regression: nonfinite query predictor",
 *          "ordinal_regression: result exceeds finite double range"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_ordinal_regression_predict(const double* cutpoints, size_t n_cutpoints,
                                                                           size_t level_count,
                                                                           const double* coefficients,
                                                                           size_t n_coefficients,
                                                                           datamunge_cmat_f64 design, double* out);

/** @brief Fits the proportional-odds model.
 *  @param options Options (NULL for the defaults).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("ordinal_regression: invalid input dimensions or
 *          controls", "... at least two levels are required", "... predictor must vary and have finite
 *          range", "... design is aliased or initial information is singular"); DATAMUNGE_LENGTH_ERROR
 *          ("ordinal_regression: parameter count exceeds capacity", "... information dimensions exceed
 *          capacity", "... score test dimensions exceed capacity"); DATAMUNGE_OVERFLOW
 *          ("ordinal_regression: marginal category spacings exceed working precision", "... fitted
 *          thresholds lose order in double precision", "... result exceeds finite double range");
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_ordinal_regression(datamunge_cmat_f64 design, const int64_t* labels,
                                                                   size_t n_labels,
                                                                   const datamunge_stats_OrdinalRegressionOptions* options,
                                                                   datamunge_stats_OrdinalRegressionResult* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_ORDINAL_REGRESSION_H */
