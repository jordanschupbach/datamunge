/** @file aft.h
 *  @brief Parametric accelerated failure time models (Weibull, exponential, log-normal,
 *         log-logistic) for exact, right-, left- and interval-censored times, fitted by damped
 *         Newton-Raphson on (beta, log sigma).
 *
 *  C++: datamunge/stats/aft.hpp wraps this API.
 *
 *  Reference: J. D. Kalbfleisch and R. L. Prentice (2002), The Statistical Analysis of Failure Time
 *  Data, 2nd ed., Wiley, chapter 2; T. M. Therneau, survival::survreg.
 */
#ifndef DATAMUNGE_STATS_AFT_H
#define DATAMUNGE_STATS_AFT_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Error distribution on the log time scale. */
typedef enum datamunge_stats_AftDistribution {
  DATAMUNGE_STATS_AFT_WEIBULL = 0,    /**< Minimum extreme value errors. */
  DATAMUNGE_STATS_AFT_EXPONENTIAL = 1, /**< Weibull with sigma = 1 fixed. */
  DATAMUNGE_STATS_AFT_LOGNORMAL = 2,   /**< Normal errors. */
  DATAMUNGE_STATS_AFT_LOGLOGISTIC = 3  /**< Logistic errors. */
} datamunge_stats_AftDistribution;

/** @brief Observed time bounds: exact (lower == upper), right (upper = inf), left (lower = 0) or interval. */
typedef struct datamunge_stats_CensoredTime {
  double lower; /**< Lower bound. */
  double upper; /**< Upper bound. */
} datamunge_stats_CensoredTime;

/** @brief Controls (C++ defaults: Weibull, 0.95, 100, 1e-10). */
typedef struct datamunge_stats_AftOptions {
  datamunge_stats_AftDistribution distribution; /**< Error distribution. */
  double confidence;                            /**< Coverage of the time-ratio intervals. */
  size_t max_iterations;                        /**< Newton iteration limit. */
  double tolerance;                             /**< Relative log-likelihood change that stops iteration. */
} datamunge_stats_AftOptions;

/** @brief Fit (arrays library-allocated; release with datamunge_stats_AftFit_clear()). */
typedef struct datamunge_stats_AftFit {
  datamunge_stats_AftDistribution distribution; /**< Error distribution. */
  size_t coefficient_count;                     /**< p + 1 (intercept first). */
  double* coefficients;                         /**< Coefficients on the log time scale. */
  double* standard_errors;                      /**< Their standard errors. */
  double scale;                                 /**< sigma. */
  double log_scale_standard_error;              /**< Standard error of log sigma (0 when fixed). */
  double* covariance;                           /**< covariance_size^2 row-major covariance. */
  size_t covariance_size;                       /**< p + 2, or p + 1 when sigma is fixed. */
  double* time_ratios;                          /**< p values exp(beta_j). */
  double* time_ratio_lower;                     /**< p lower Wald ends. */
  double* time_ratio_upper;                     /**< p upper Wald ends. */
  double log_likelihood;                        /**< Log likelihood (time scale). */
  double null_log_likelihood;                   /**< Intercept-only log likelihood. */
  double chi_square;                            /**< Likelihood-ratio statistic. */
  size_t degrees_of_freedom;                    /**< p. */
  double p_value;                               /**< Upper chi-square tail. */
  size_t iterations;                            /**< Newton iterations. */
  int converged;                                /**< Nonzero when the tolerance was met. */
} datamunge_stats_AftFit;

/** @brief Releases @p fit and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_stats_AftFit_clear(datamunge_stats_AftFit* fit);

/** @brief Fits an AFT model to @p n censored times with covariate rows (an intercept is added).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("fit_aft: need one covariate row per time",
 *          "fit_aft: confidence must be in (0, 1)", "fit_aft: invalid censored time", "fit_aft: every
 *          observation is right-censored", "fit_aft: covariates must be finite", "fit_aft: covariates are
 *          collinear"); DATAMUNGE_RUNTIME_ERROR ("fit_aft: interval probability underflowed", "fit_aft:
 *          starting values give a nonfinite likelihood", "fit_aft: step halving failed to improve the
 *          likelihood", "fit_aft: information matrix is singular"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_fit_aft(const datamunge_stats_CensoredTime* times, size_t n,
                                                        datamunge_cmat_f64 covariates,
                                                        const datamunge_stats_AftOptions* options,
                                                        datamunge_stats_AftFit* out);

/** @brief Quantile p of the time at @p covariates (coefficient_count - 1 values).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("AftFit::predict_quantile: invalid covariates or
 *          probability"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_aft_predict_quantile(datamunge_stats_AftDistribution distribution,
                                                                     const double* coefficients,
                                                                     size_t coefficient_count, double scale,
                                                                     const double* covariates, size_t covariate_count,
                                                                     double p, double* out);

/** @brief Survival probability at @p time for @p covariates.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("AftFit::predict_survival: invalid covariates or
 *          time"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_aft_predict_survival(datamunge_stats_AftDistribution distribution,
                                                                     const double* coefficients,
                                                                     size_t coefficient_count, double scale,
                                                                     double time, const double* covariates,
                                                                     size_t covariate_count, double* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_AFT_H */
