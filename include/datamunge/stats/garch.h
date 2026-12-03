/** @file garch.h
 *  @brief ARCH-LM test for conditional heteroskedasticity and Gaussian GARCH(p, q) estimation with forecasts.
 *
 *  C++: datamunge/stats/garch.hpp wraps this API. Arrays in datamunge_stats_GarchFit are
 *  library-allocated and released by datamunge_stats_GarchFit_clear().
 */
#ifndef DATAMUNGE_STATS_GARCH_H
#define DATAMUNGE_STATS_GARCH_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Result of datamunge_stats_arch_lm_test(). */
typedef struct datamunge_stats_ArchLmTest {
  double lm;           /**< Engle's LM statistic (m - ddof) R^2. */
  double lm_p_value;   /**< Upper chi-square(L) p-value of `lm`. */
  double f;            /**< F statistic of the auxiliary regression. */
  double f_p_value;    /**< Upper F(L, m - L - 1) p-value of `f`. */
  size_t lags;         /**< Lags L of squared residuals. */
  size_t observations; /**< Auxiliary-regression sample size m = n - L. */
} datamunge_stats_ArchLmTest;

/** @brief Engle's Lagrange-multiplier test for ARCH effects (statsmodels `het_arch`).
 *  @param residuals  n finite residuals.
 *  @param n          Number of residuals.
 *  @param lags       Number of lags L (positive).
 *  @param ddof       Degrees of freedom subtracted from m in the LM statistic.
 *  @param out        Result.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("arch_lm_test: need at least one lag",
 *          "arch_lm_test: too few observations for the lags", "arch_lm_test: residuals must be finite",
 *          "arch_lm_test: squared residuals are constant", "garch: singular information matrix");
 *          a failure of datamunge_random_regularized_incomplete_beta(); DATAMUNGE_RUNTIME_ERROR
 *          (eigensolver failed); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_arch_lm_test(const double* residuals, size_t n, size_t lags,
                                                             size_t ddof, datamunge_stats_ArchLmTest* out);

/** @brief Mean specification for datamunge_stats_fit_garch(). */
typedef enum datamunge_stats_GarchMean {
  DATAMUNGE_STATS_GARCH_MEAN_ZERO = 0,    /**< y_t = e_t. */
  DATAMUNGE_STATS_GARCH_MEAN_CONSTANT = 1 /**< y_t = mu + e_t, mu estimated jointly. */
} datamunge_stats_GarchMean;

/** @brief Options for datamunge_stats_fit_garch(). Any mean value other than CONSTANT acts as ZERO. */
typedef struct datamunge_stats_GarchOptions {
  size_t arch_order;              /**< p: lags of e^2 (positive; C++ default 1). */
  size_t garch_order;             /**< q: lags of sigma^2 (0 gives ARCH(p); C++ default 1). */
  datamunge_stats_GarchMean mean; /**< Mean model (C++ default: constant). */
  size_t max_iterations;          /**< L-BFGS iteration limit (C++ default 1000). */
} datamunge_stats_GarchOptions;

/** @brief A fitted GARCH(p, q). With k = (mean estimated) + 1 + p + q parameters and n observations. */
typedef struct datamunge_stats_GarchFit {
  double mu;                       /**< Mean (0 for the zero-mean model). */
  double omega;                    /**< Variance intercept. */
  size_t arch_order;               /**< p (length of `alpha`). */
  size_t garch_order;              /**< q (length of `beta`). */
  size_t parameter_count;          /**< k (length of `parameters` and the standard errors). */
  size_t observations;             /**< n (length of the three series). */
  double* alpha;                   /**< p ARCH coefficients. */
  double* beta;                    /**< q GARCH coefficients. */
  double* parameters;              /**< k estimates: mu (if estimated), omega, alpha, beta. */
  double* standard_errors;         /**< k Bollerslev-Wooldridge sandwich standard errors (NaN when singular). */
  double* classical_standard_errors; /**< k inverse-Hessian standard errors (NaN when singular). */
  double log_likelihood;           /**< Gaussian log likelihood. */
  double aic;                      /**< -2 l + 2 k. */
  double bic;                      /**< -2 l + k ln n. */
  double persistence;              /**< Sum of alpha and beta. */
  double unconditional_variance;   /**< omega / (1 - persistence). */
  double backcast;                 /**< Presample value of e^2 and sigma^2. */
  double* residuals;               /**< n residuals y_t - mu. */
  double* conditional_variance;    /**< n conditional variances (NaN from the first nonpositive or nonfinite one). */
  double* standardized_residuals;  /**< n standardized residuals. */
  int converged;                   /**< Whether the optimizer's gradient condition was met. */
} datamunge_stats_GarchFit;

/** @brief Releases the arrays of @p fit and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_stats_GarchFit_clear(datamunge_stats_GarchFit* fit);

/** @brief Fits a Gaussian GARCH(p, q) by maximum likelihood (L-BFGS in constrained coordinates from
 *  four starts, then Newton refinement on the natural parameters).
 *  @param y        n finite returns.
 *  @param n        Number of returns.
 *  @param options  Orders and mean model.
 *  @param out      Result (overwritten; release with datamunge_stats_GarchFit_clear()).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("fit_garch: arch_order must be positive",
 *          "fit_garch: data must be finite", "fit_garch: too few observations",
 *          "fit_garch: data have no variation"); DATAMUNGE_RUNTIME_ERROR (eigensolver failed);
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_fit_garch(const double* y, size_t n,
                                                          datamunge_stats_GarchOptions options,
                                                          datamunge_stats_GarchFit* out);

/** @brief Multi-step conditional variance forecasts E_T[sigma^2_{T+h}], h = 1..horizon.
 *  @param omega                 Variance intercept.
 *  @param alpha                 p ARCH coefficients.
 *  @param p                     ARCH order.
 *  @param beta                  q GARCH coefficients.
 *  @param q                     GARCH order.
 *  @param residuals             n known residuals.
 *  @param n                     Number of residuals.
 *  @param conditional_variance  Known conditional variances (at least n of them when q > 0 and n > 0).
 *  @param variance_count        Number of conditional variances.
 *  @param backcast              Presample value.
 *  @param horizon               Steps (positive).
 *  @param out                   horizon forecasts.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("forecast_garch_variance: horizon must be positive",
 *          "forecast_garch_variance: fewer conditional variances than residuals"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_forecast_garch_variance(double omega, const double* alpha, size_t p,
                                                                        const double* beta, size_t q,
                                                                        const double* residuals, size_t n,
                                                                        const double* conditional_variance,
                                                                        size_t variance_count, double backcast,
                                                                        size_t horizon, double* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_GARCH_H */
