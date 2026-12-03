/** @file spatial_regression.h
 *  @brief Maximum-likelihood spatial lag (SAR) and spatial error (SEM) regressions with
 *         asymptotic standard errors, likelihood-ratio tests and lag-model impacts.
 *
 *  The spatial parameter maximises the concentrated log-likelihood over a 200-point grid
 *  refined by golden-section search. log|I - r W| comes from the eigenvalues of the
 *  symmetrised W when W is similar to a symmetric matrix (checked against LU), and from LU
 *  otherwise.
 *
 *  C++: datamunge/stats/spatial_regression.hpp wraps this API.
 *
 *  References: L. Anselin (1988), Spatial Econometrics: Methods and Models, Kluwer; J. LeSage
 *  and R. K. Pace (2009), Introduction to Spatial Econometrics, CRC; R. Bivand and G. Piras
 *  (2015), Comparing implementations of estimation methods for spatial econometrics, JSS 63(18).
 */
#ifndef DATAMUNGE_STATS_SPATIAL_REGRESSION_H
#define DATAMUNGE_STATS_SPATIAL_REGRESSION_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Search bounds (NaN selects 1 / extreme eigenvalue of W, or -1 / 1). */
typedef struct datamunge_stats_SpatialRegressionOptions {
  double lower; /**< Lower bound, or NaN. */
  double upper; /**< Upper bound, or NaN. */
} datamunge_stats_SpatialRegressionOptions;

/** @brief Average impacts of one regressor in the lag model. */
typedef struct datamunge_stats_SpatialImpact {
  double direct;   /**< beta_k tr((I - rho W)^{-1}) / n. */
  double indirect; /**< total - direct. */
  double total;    /**< beta_k 1'(I - rho W)^{-1} 1 / n. */
} datamunge_stats_SpatialImpact;

/** @brief Library-owned result; release with datamunge_stats_SpatialRegressionResult_clear(). */
typedef struct datamunge_stats_SpatialRegressionResult {
  double spatial_parameter;               /**< rho (lag) or lambda (error). */
  double spatial_se;                      /**< Its asymptotic standard error. */
  double spatial_z;                       /**< Wald z. */
  double spatial_p_value;                 /**< Two-sided normal p-value. */
  size_t p;                               /**< Number of coefficients. */
  double* coefficients;                   /**< p coefficients. */
  double* standard_errors;                /**< p standard errors. */
  double* z;                              /**< p Wald z statistics. */
  double* p_values;                       /**< p two-sided p-values. */
  double sigma2;                          /**< ML innovation variance. */
  double log_likelihood;                  /**< Maximised log-likelihood. */
  double ols_log_likelihood;              /**< OLS log-likelihood. */
  double lr_statistic;                    /**< 2 (log_likelihood - ols_log_likelihood), at least 0. */
  double lr_p_value;                      /**< Chi-squared(1) p-value. */
  double aic;                             /**< -2 log_likelihood + 2 (p + 2). */
  double lower;                           /**< Search lower bound used. */
  double upper;                           /**< Search upper bound used. */
  size_t n;                               /**< Observations. */
  double* fitted;                         /**< n fitted values. */
  double* residuals;                      /**< n innovations. */
  datamunge_stats_SpatialImpact* impacts; /**< Lag model: p impacts; error model: NULL. */
  size_t impact_count;                    /**< p (lag) or 0 (error). */
} datamunge_stats_SpatialRegressionResult;

/** @brief Releases a result and zeroes it (NULL is accepted).  @param r The result. */
DATAMUNGE_C_API void datamunge_stats_SpatialRegressionResult_clear(datamunge_stats_SpatialRegressionResult* r);

/** @brief Spatial lag model y = rho W y + X beta + e.
 *  @param y Response.  @param n Its length.  @param x n x p design.  @param weights n x n
 *         weights (zero diagonal).  @param options Bounds.  @param out Receives the fit.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("spatial regression: need n > p + 1 and
 *          matching y, X and W", "spatial regression: inputs must be finite", "spatial
 *          regression: the weight diagonal must be zero", "spatial regression: the search
 *          interval is empty"); DATAMUNGE_RUNTIME_ERROR ("spatial regression: the design matrix
 *          is rank deficient", "spatial regression: I - rho W is singular", "spatial
 *          regression: the information matrix is singular", eigensolver failures);
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_spatial_lag_regression(
    const double* y, size_t n, datamunge_cmat_f64 x, datamunge_cmat_f64 weights,
    const datamunge_stats_SpatialRegressionOptions* options, datamunge_stats_SpatialRegressionResult* out);

/** @brief Spatial error model y = X beta + u, u = lambda W u + e (arguments and errors as the
 *         lag model; no impacts). */
DATAMUNGE_C_API datamunge_status datamunge_stats_spatial_error_regression(
    const double* y, size_t n, datamunge_cmat_f64 x, datamunge_cmat_f64 weights,
    const datamunge_stats_SpatialRegressionOptions* options, datamunge_stats_SpatialRegressionResult* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_SPATIAL_REGRESSION_H */
