/** @file missing_data.h
 *  @brief Missing-data patterns, EM for the multivariate normal with values missing at random,
 *         Little's MCAR test and regressions from a mean and covariance.
 *
 *  Missing values are NaN. C++: datamunge/stats/missing_data.hpp wraps this API.
 */
#ifndef DATAMUNGE_STATS_MISSING_DATA_H
#define DATAMUNGE_STATS_MISSING_DATA_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Distinct missingness patterns (library-allocated; release with
 *  datamunge_stats_MissingPatterns_clear()). Patterns are ordered by decreasing number of observed
 *  variables, ties by first appearance. */
typedef struct datamunge_stats_MissingPatterns {
  size_t count;            /**< Number of patterns. */
  size_t cols;             /**< Variables per pattern. */
  unsigned char* observed; /**< count x cols flags (1 = observed). */
  size_t* starts;          /**< count + 1 offsets into rows. */
  size_t* rows;            /**< Row indices of each pattern, increasing within a pattern. */
} datamunge_stats_MissingPatterns;

/** @brief Releases @p p and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_stats_MissingPatterns_clear(datamunge_stats_MissingPatterns* p);

/** @brief Groups the rows of @p data by which variables are observed (not NaN).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("missing_patterns: empty data", "missing_patterns:
 *          values must be finite or NaN"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_missing_patterns(datamunge_cmat_f64 data,
                                                                 datamunge_stats_MissingPatterns* out);

/** @brief EM controls (C++ defaults: 10000, 1e-10). */
typedef struct datamunge_stats_MvnEmOptions {
  size_t max_iterations; /**< Iteration limit. */
  double tolerance;      /**< Relative change tolerance per mean/covariance entry. */
} datamunge_stats_MvnEmOptions;

/** @brief EM summary (the mean and covariance go to caller buffers). */
typedef struct datamunge_stats_MvnEmResult {
  double log_likelihood;   /**< Observed-data log likelihood at the estimates. */
  size_t iterations;       /**< EM iterations. */
  int converged;           /**< Nonzero if the tolerance was met. */
  double convergence_rate; /**< Ratio of the last two parameter changes. */
  size_t cases;            /**< Rows with at least one observed value. */
  size_t patterns;         /**< Distinct patterns among those rows. */
} datamunge_stats_MvnEmResult;

/** @brief ML mean and covariance (divisor n) of @p data with NaN missing values.
 *  @param mean        Output, data.cols values.
 *  @param covariance  Output, data.cols x data.cols row-major.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT (pattern errors, "em_multivariate_normal: need at
 *          least two cases with observed values", "em_multivariate_normal: a variable has no observed
 *          values"); DATAMUNGE_RUNTIME_ERROR ("em_multivariate_normal: singular covariance of observed
 *          variables"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_em_multivariate_normal(datamunge_cmat_f64 data,
                                                                       const datamunge_stats_MvnEmOptions* options,
                                                                       datamunge_stats_MvnEmResult* out, double* mean,
                                                                       double* covariance);

/** @brief Little's MCAR test summary. */
typedef struct datamunge_stats_LittleMcarTest {
  double statistic;                /**< Sum over patterns of n_j times the Mahalanobis distance of the means. */
  double df;                       /**< Sum of observed variables over patterns minus p. */
  double p_value;                  /**< Upper-tail chi-square p-value. */
  size_t patterns;                 /**< Patterns with at least one observed variable. */
  datamunge_stats_MvnEmResult fit; /**< EM summary used by the test. */
} datamunge_stats_LittleMcarTest;

/** @brief Little's chi-square test that values are missing completely at random.
 *  @param mean, covariance  Outputs of the EM fit, as for datamunge_stats_em_multivariate_normal().
 *  @return As datamunge_stats_em_multivariate_normal(), plus DATAMUNGE_INVALID_ARGUMENT
 *          ("little_mcar_test: need at least two missing-data patterns"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_little_mcar_test(datamunge_cmat_f64 data,
                                                                 const datamunge_stats_MvnEmOptions* options,
                                                                 datamunge_stats_LittleMcarTest* out, double* mean,
                                                                 double* covariance);

/** @brief Regression summary derived from a mean and covariance. */
typedef struct datamunge_stats_MvnRegression {
  double intercept;         /**< mu_y - beta' mu_x. */
  double residual_variance; /**< sigma_yy - Sigma_yx beta. */
  double r_squared;         /**< 1 - residual variance / sigma_yy (0 when sigma_yy <= 0). */
} datamunge_stats_MvnRegression;

/** @brief Regression of variable @p response on @p predictors (@p predictor_count distinct indices).
 *  @param slopes  Output, predictor_count values.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("mvn_regression: mean, covariance and response index
 *          must agree", "mvn_regression: predictors must be distinct, in range and not the response");
 *          DATAMUNGE_RUNTIME_ERROR ("mvn_regression: singular predictor covariance"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_mvn_regression(const double* mean, size_t p,
                                                               datamunge_cmat_f64 covariance, size_t response,
                                                               const size_t* predictors, size_t predictor_count,
                                                               datamunge_stats_MvnRegression* out, double* slopes);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_MISSING_DATA_H */
