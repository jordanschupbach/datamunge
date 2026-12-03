/** @file gev.h
 *  @brief Generalized extreme value (GEV) distribution: cdf, quantile and log density; maximum
 *         likelihood and L-moment fits; the Gumbel likelihood-ratio test; return levels with
 *         Wald and profile-likelihood intervals.
 *
 *  C++: datamunge/stats/gev.hpp wraps this API.
 *
 *  Reference: J. R. M. Hosking, J. R. Wallis and E. F. Wood (1985), Estimation of the generalized
 *  extreme-value distribution by the method of probability-weighted moments, Technometrics 27,
 *  251-261; S. Coles (2001), An Introduction to Statistical Modeling of Extreme Values, Springer.
 */
#ifndef DATAMUNGE_STATS_GEV_H
#define DATAMUNGE_STATS_GEV_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief GEV estimator (C++ GevMethod). */
typedef enum datamunge_stats_GevMethod {
  DATAMUNGE_STATS_GEV_MAXIMUM_LIKELIHOOD = 0, /**< Newton-Raphson from the L-moment start. */
  DATAMUNGE_STATS_GEV_L_MOMENTS = 1           /**< Hosking-Wallis-Wood L-moment estimator. */
} datamunge_stats_GevMethod;

/** @brief Fit options (C++ GevOptions). */
typedef struct datamunge_stats_GevOptions {
  datamunge_stats_GevMethod method; /**< Estimator. */
  bool gumbel;                      /**< Fix the shape at 0. */
  size_t max_iterations;            /**< Newton iterations. */
  double tolerance;                 /**< Convergence tolerance on the Newton step. */
} datamunge_stats_GevOptions;

/** @brief The default options: maximum likelihood, free shape, 200 iterations, tolerance 1e-10. */
DATAMUNGE_C_API datamunge_stats_GevOptions datamunge_stats_GevOptions_default(void);

/** @brief A fitted GEV (C++ GevFit). The covariance is covariance_size x covariance_size
 *         row-major in the first entries of @p covariance (size 0 for L-moment fits or a
 *         non-positive-definite information). */
typedef struct datamunge_stats_GevFit {
  double location;        /**< Location. */
  double scale;           /**< Scale. */
  double shape;           /**< Shape (0 for Gumbel). */
  double location_se;     /**< Standard error (NaN without covariance). */
  double scale_se;        /**< Standard error. */
  double shape_se;        /**< Standard error (NaN for Gumbel). */
  double covariance[9];   /**< Inverse observed information of (mu, sigma[, xi]). */
  size_t covariance_size; /**< 0, 2 or 3. */
  double log_likelihood;  /**< Log likelihood at the estimate. */
  double aic;             /**< -2 l + 2 k. */
  size_t n;               /**< Number of maxima. */
  bool gumbel;            /**< Whether the shape was fixed at 0. */
  size_t iterations;      /**< Newton iterations. */
  bool converged;         /**< Whether the Newton step fell below tolerance. */
} datamunge_stats_GevFit;

/** @brief Likelihood-ratio test of Gumbel against GEV (C++ GumbelTest). */
typedef struct datamunge_stats_GumbelTest {
  datamunge_stats_GevFit gev;    /**< Unrestricted fit. */
  datamunge_stats_GevFit gumbel; /**< Gumbel fit. */
  double statistic;              /**< 2 (l_GEV - l_Gumbel), at least 0. */
  double p_value;                /**< Chi-square(1) upper tail. */
} datamunge_stats_GumbelTest;

/** @brief Return level with intervals (C++ ReturnLevel). */
typedef struct datamunge_stats_GevReturnLevel {
  double period;         /**< Return period T. */
  double level;          /**< The 1 - 1/T quantile. */
  double standard_error; /**< Delta-method standard error. */
  double wald_lower;     /**< Lower Wald limit. */
  double wald_upper;     /**< Upper Wald limit. */
  double profile_lower;  /**< Lower profile limit (NaN if not found). */
  double profile_upper;  /**< Upper profile limit (NaN if not found). */
} datamunge_stats_GevReturnLevel;

/** @brief GEV distribution function.
 *  @return DATAMUNGE_INVALID_ARGUMENT ("gev_cdf: scale must be positive"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_gev_cdf(double x, double location, double scale, double shape,
                                                        double* out);

/** @brief GEV quantile.
 *  @return DATAMUNGE_INVALID_ARGUMENT ("gev_quantile: need p in (0, 1) and scale > 0"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_gev_quantile(double p, double location, double scale, double shape,
                                                             double* out);

/** @brief GEV log density (-inf outside the support).
 *  @return DATAMUNGE_INVALID_ARGUMENT ("gev_log_density: scale must be positive"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_gev_log_density(double x, double location, double scale,
                                                                double shape, double* out);

/** @brief Fits a GEV (or Gumbel) model to block maxima.
 *  @param options Options (NULL for the defaults).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("fit_gev: need at least 3 maxima",
 *          "fit_gev: maxima must be finite", "fit_gev: maxima must not all be equal");
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_fit_gev(const double* maxima, size_t n,
                                                        const datamunge_stats_GevOptions* options,
                                                        datamunge_stats_GevFit* out);

/** @brief Likelihood-ratio test of the Gumbel restriction.
 *  @return The errors of datamunge_stats_fit_gev(). */
DATAMUNGE_C_API datamunge_status datamunge_stats_gumbel_test(const double* maxima, size_t n,
                                                            datamunge_stats_GumbelTest* out);

/** @brief Return level of a maximum-likelihood fit given by its parameters, log likelihood and
 *         covariance (k x k; k = covariance.rows, the shape is profiled when k is 3).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("gev_return_level: need period > 1 and
 *          confidence in (0, 1)", "gev_return_level: needs a maximum-likelihood fit with a
 *          covariance", the data errors of datamunge_stats_fit_gev()); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_gev_return_level(double location, double scale, double shape,
                                                                 double log_likelihood, datamunge_cmat_f64 covariance,
                                                                 const double* maxima, size_t n, double period,
                                                                 double confidence,
                                                                 datamunge_stats_GevReturnLevel* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_GEV_H */
