/** @file dirichlet_regression.h
 *  @brief Dirichlet regression with the alternative (mean and precision) parametrization: additive
 *         log-ratio mean submodels against a base part and a log-linear precision, fitted by Fisher
 *         scoring with observed-information standard errors.
 *
 *  C++: datamunge/stats/dirichlet_regression.hpp wraps this API.
 *
 *  Reference: M. J. Maier (2014), DirichletReg: Dirichlet regression for compositional data in R,
 *  Research Report Series 125, WU Vienna; M. Smithson and J. Verkuilen (2006), A better lemon squeezer?,
 *  Psychological Methods 11(1), 54-71.
 */
#ifndef DATAMUNGE_STATS_DIRICHLET_REGRESSION_H
#define DATAMUNGE_STATS_DIRICHLET_REGRESSION_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Controls (C++ defaults: base 0, compression on, 200, 1e-10). */
typedef struct datamunge_stats_DirichletRegressionOptions {
  size_t base;             /**< Reference part with mean coefficients fixed at 0. */
  int compress_boundaries; /**< Nonzero compresses 0/1 closed responses to (y (n - 1) + 1/D) / n. */
  size_t max_iterations;   /**< Fisher-scoring iterations. */
  double tolerance;        /**< Tolerance on the largest coefficient step. */
} datamunge_stats_DirichletRegressionOptions;

/** @brief Fit (row-major arrays library-allocated; release with datamunge_stats_DirichletRegression_clear()). */
typedef struct datamunge_stats_DirichletRegression {
  size_t n, d, p, q;                  /**< Rows, parts, mean and precision design columns. */
  double* mean_coefficients;          /**< p x d (0 for the base part). */
  double* mean_standard_errors;       /**< p x d (NaN for the base part or without a covariance). */
  double* precision_coefficients;     /**< q precision coefficients. */
  double* precision_standard_errors;  /**< q standard errors (NaN without a covariance). */
  double* covariance;                 /**< covariance_size^2 inverse observed information (NULL when singular). */
  size_t covariance_size;             /**< k, or 0 when the observed information is not positive definite. */
  double log_likelihood;              /**< Maximized log likelihood. */
  double aic;                         /**< -2 l + 2 k. */
  double bic;                         /**< -2 l + k log n. */
  size_t parameters;                  /**< k = p (D - 1) + q. */
  size_t iterations;                  /**< Fisher-scoring iterations. */
  int converged;                      /**< Nonzero when the tolerance was reached. */
  size_t base;                        /**< Reference part. */
  int compressed;                     /**< Nonzero when the boundary compression was applied. */
  double* fitted_mean;                /**< n x d expected compositions. */
  double* fitted_precision;           /**< n precisions. */
  double* fitted_alpha;               /**< n x d Dirichlet parameters. */
  double* standardized_residuals;     /**< n x d standardized residuals. */
} datamunge_stats_DirichletRegression;

/** @brief Releases @p fit and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_stats_DirichletRegression_clear(datamunge_stats_DirichletRegression* fit);

/** @brief Fits a Dirichlet regression of the compositions in @p response (n x D).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("dirichlet_regression: designs and response must
 *          share rows; D >= 2", "dirichlet_regression: base part out of range", "dirichlet_regression:
 *          input must be finite", "dirichlet_regression: response must be nonnegative",
 *          "dirichlet_regression: every response row needs a positive sum", "dirichlet_regression:
 *          response has 0 or 1 values and compression is off"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_dirichlet_regression(
    datamunge_cmat_f64 mean_design, datamunge_cmat_f64 precision_design, datamunge_cmat_f64 response,
    const datamunge_stats_DirichletRegressionOptions* options, datamunge_stats_DirichletRegression* out);

/** @brief Means, precisions and Dirichlet parameters at new designs, from coefficients (p x D, base
 *         column ignored) and @p q precision coefficients.
 *  @param mean Output, rows x D row-major.
 *  @param precision Optional output, one value per row. Pass NULL to omit it.
 *  @param alpha Optional output, rows x D row-major. Pass NULL to omit it.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("DirichletRegression::predict: design shapes do
 *          not match the fit"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_dirichlet_predict(datamunge_cmat_f64 mean_coefficients,
                                                                  const double* precision_coefficients, size_t q,
                                                                  size_t base, datamunge_cmat_f64 mean_design,
                                                                  datamunge_cmat_f64 precision_design, double* mean,
                                                                  double* precision, double* alpha);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_DIRICHLET_REGRESSION_H */
