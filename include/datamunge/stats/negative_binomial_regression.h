/** @file negative_binomial_regression.h
 *  @brief NB2 negative binomial regression (variance mu + alpha mu^2) with a log link, fitted by
 *         profiling the dispersion over conditional Newton coefficient fits.
 *
 *  C++: datamunge/stats/negative_binomial_regression.hpp wraps this API.
 *
 *  Reference: A. C. Cameron and P. K. Trivedi (2013), Regression Analysis of Count Data, 2nd ed.,
 *  Cambridge University Press, chapter 3.
 */
#ifndef DATAMUNGE_STATS_NEGATIVE_BINOMIAL_REGRESSION_H
#define DATAMUNGE_STATS_NEGATIVE_BINOMIAL_REGRESSION_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Fit diagnostic (C++ NegativeBinomialRegressionStatus). */
typedef enum datamunge_stats_NegativeBinomialRegressionStatus {
  DATAMUNGE_STATS_NEGATIVE_BINOMIAL_CONVERGED = 0,        /**< Interior maximum with joint information. */
  DATAMUNGE_STATS_NEGATIVE_BINOMIAL_POISSON_BOUNDARY = 1, /**< Maximum at zero overdispersion. */
  DATAMUNGE_STATS_NEGATIVE_BINOMIAL_ITERATION_LIMIT = 2,  /**< A search used its budget. */
  DATAMUNGE_STATS_NEGATIVE_BINOMIAL_SEPARATED = 3,        /**< A coefficient recession direction. */
  DATAMUNGE_STATS_NEGATIVE_BINOMIAL_NUMERICAL_FAILURE = 4 /**< Rank or curvature was lost. */
} datamunge_stats_NegativeBinomialRegressionStatus;

/** @brief Fit options (C++ NegativeBinomialRegressionOptions). */
typedef struct datamunge_stats_NegativeBinomialRegressionOptions {
  const double* offset;  /**< Log-scale offsets (NULL / 0 for none). */
  size_t offset_size;    /**< Number of offsets. */
  const double* weights; /**< Case weights (NULL / 0 for unit weights). */
  size_t weights_size;   /**< Number of weights. */
  size_t max_iterations; /**< Updates per coefficient fit or dispersion bracket (default 100). */
  double tolerance;      /**< Tolerance in (0, 1) (default 1e-8). */
} datamunge_stats_NegativeBinomialRegressionOptions;

/** @brief Fit (C++ NegativeBinomialRegressionResult). Arrays are library-allocated; release them
 *         with datamunge_stats_NegativeBinomialRegressionResult_clear(). */
typedef struct datamunge_stats_NegativeBinomialRegressionResult {
  double* coefficients;   /**< p log-mean coefficients. */
  size_t p;               /**< Number of coefficients. */
  double dispersion;      /**< Alpha. */
  double* covariance;     /**< covariance_size^2 row-major (coefficients then alpha), or NULL. */
  size_t covariance_size; /**< p + 1 for an interior fit, p at the Poisson boundary, else 0. */
  double* fitted;         /**< n fitted means. */
  size_t n;               /**< Rows. */
  double log_likelihood;  /**< Full weighted log likelihood. */
  datamunge_stats_NegativeBinomialRegressionStatus status; /**< Diagnostic. */
} datamunge_stats_NegativeBinomialRegressionResult;

/** @brief The default options. */
DATAMUNGE_C_API datamunge_stats_NegativeBinomialRegressionOptions
datamunge_stats_NegativeBinomialRegressionOptions_default(void);

/** @brief Releases the arrays of @p result and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_stats_NegativeBinomialRegressionResult_clear(
    datamunge_stats_NegativeBinomialRegressionResult* result);

/** @brief Mean counts exp(offset + design coefficients) into @p out (design.rows values).
 *  @param offset Offsets (NULL / 0 for none, else design.rows values).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("negative_binomial_regression: invalid prediction
 *          design or offset"); DATAMUNGE_OVERFLOW ("negative_binomial_regression: result exceeds finite
 *          double range"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_negative_binomial_regression_predict(
    const double* coefficients, size_t n_coefficients, datamunge_cmat_f64 design, const double* offset,
    size_t offset_size, double* out);

/** @brief Fits NB2 regression to @p counts (n values).
 *  @param options Options (NULL for the defaults).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("negative_binomial_regression: invalid input, or
 *          all counts are zero", "... design has a zero column", "... design is numerically rank
 *          deficient", "... initial Poisson information is singular"); DATAMUNGE_LENGTH_ERROR
 *          ("negative_binomial_regression: covariance dimensions exceed capacity"); DATAMUNGE_OVERFLOW;
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_negative_binomial_regression(
    datamunge_cmat_f64 design, const size_t* counts, size_t n_counts,
    const datamunge_stats_NegativeBinomialRegressionOptions* options,
    datamunge_stats_NegativeBinomialRegressionResult* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_NEGATIVE_BINOMIAL_REGRESSION_H */
