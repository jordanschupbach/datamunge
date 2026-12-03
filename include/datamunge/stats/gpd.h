/** @file gpd.h
 *  @brief Generalized Pareto distribution (GPD) of threshold excesses: cdf, quantile, log
 *         density, maximum-likelihood fits, return levels with Wald and profile intervals, and
 *         threshold-choice diagnostics.
 *
 *  C++: datamunge/stats/gpd.hpp wraps this API.
 *
 *  Reference: S. Coles (2001), An Introduction to Statistical Modeling of Extreme Values,
 *  Springer, chapter 4.
 */
#ifndef DATAMUNGE_STATS_GPD_H
#define DATAMUNGE_STATS_GPD_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Fit options (C++ GpdOptions). */
typedef struct datamunge_stats_GpdOptions {
  bool exponential;      /**< Fix the shape at 0. */
  size_t max_iterations; /**< Newton iterations. */
  double tolerance;      /**< Newton step tolerance. */
} datamunge_stats_GpdOptions;

/** @brief The default options: free shape, 200 iterations, tolerance 1e-10. */
DATAMUNGE_C_API datamunge_stats_GpdOptions datamunge_stats_GpdOptions_default(void);

/** @brief A fitted GPD (C++ GpdFit). The covariance of (sigma[, xi]) is
 *         covariance_size x covariance_size row-major in the first entries of @p covariance
 *         (size 0 when the information is not positive definite). */
typedef struct datamunge_stats_GpdFit {
  double threshold;       /**< u. */
  double scale;           /**< Scale. */
  double shape;           /**< Shape (0 when exponential). */
  double scale_se;        /**< Standard error. */
  double shape_se;        /**< Standard error (NaN when exponential). */
  double covariance[4];   /**< Inverse observed information. */
  size_t covariance_size; /**< 0, 1 or 2. */
  double log_likelihood;  /**< Log likelihood of the excesses. */
  size_t exceedances;     /**< Observations above u. */
  size_t observations;    /**< All observations. */
  double exceedance_rate; /**< exceedances / observations. */
  bool exponential;       /**< Whether the shape was fixed at 0. */
  size_t iterations;      /**< Newton iterations. */
  bool converged;         /**< Whether Newton converged. */
} datamunge_stats_GpdFit;

/** @brief Return level (C++ GpdReturnLevel). */
typedef struct datamunge_stats_GpdReturnLevel {
  double period;         /**< Return period. */
  double observations;   /**< m = period x observations per period. */
  double level;          /**< x_m. */
  double standard_error; /**< Delta-method standard error. */
  double wald_lower;     /**< Lower Wald limit. */
  double wald_upper;     /**< Upper Wald limit. */
  double profile_lower;  /**< Lower profile limit (NaN if not found). */
  double profile_upper;  /**< Upper profile limit (NaN if not found). */
} datamunge_stats_GpdReturnLevel;

/** @brief Threshold diagnostics at one threshold (C++ ThresholdDiagnostic). */
typedef struct datamunge_stats_ThresholdDiagnostic {
  double threshold;            /**< u. */
  size_t exceedances;          /**< k. */
  double mean_excess;          /**< Mean of the excesses. */
  double mean_excess_lower;    /**< Normal-theory lower limit. */
  double mean_excess_upper;    /**< Upper limit. */
  double shape;                /**< Fitted shape (NaN under 10 exceedances). */
  double shape_lower;          /**< Wald lower limit. */
  double shape_upper;          /**< Upper limit. */
  double modified_scale;       /**< sigma - xi u. */
  double modified_scale_lower; /**< Delta-method lower limit. */
  double modified_scale_upper; /**< Upper limit. */
} datamunge_stats_ThresholdDiagnostic;

/** @brief GPD distribution function of an excess.
 *  @return DATAMUNGE_INVALID_ARGUMENT ("gpd_cdf: scale must be positive"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_gpd_cdf(double y, double scale, double shape, double* out);

/** @brief GPD quantile.
 *  @return DATAMUNGE_INVALID_ARGUMENT ("gpd_quantile: need p in [0, 1) and scale > 0"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_gpd_quantile(double p, double scale, double shape, double* out);

/** @brief GPD log density (-inf outside the support).
 *  @return DATAMUNGE_INVALID_ARGUMENT ("gpd_log_density: scale must be positive"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_gpd_log_density(double y, double scale, double shape, double* out);

/** @brief Fits a GPD to the excesses of @p data over @p threshold.
 *  @param options Options (NULL for the defaults).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("fit_gpd: data and threshold must be finite",
 *          "fit_gpd: need at least 3 exceedances"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_fit_gpd(const double* data, size_t n, double threshold,
                                                        const datamunge_stats_GpdOptions* options,
                                                        datamunge_stats_GpdFit* out);

/** @brief Return level of @p fit over @p period periods of @p per_period observations, with
 *         extremal index @p extremal_index. Covariance entries beyond covariance_size count as 0.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("gpd_return_level: need per_period > 0 and
 *          confidence in (0, 1)", "gpd_return_level: extremal_index must be in (0, 1]",
 *          "gpd_return_level: the fit has no covariance", "gpd_return_level: period too short
 *          (m * zeta * theta must exceed 1)"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_gpd_return_level(const datamunge_stats_GpdFit* fit, const double* data,
                                                                 size_t n, double period, double per_period,
                                                                 double confidence, double extremal_index,
                                                                 datamunge_stats_GpdReturnLevel* out);

/** @brief Mean-residual-life and parameter-stability diagnostics at each threshold with at least
 *         two exceedances.
 *  @param out       Receives a library-allocated array (release with datamunge_free; NULL when empty).
 *  @param out_size  Receives its length.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("threshold_diagnostics: finite data and
 *          confidence in (0, 1) required", fit errors); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_threshold_diagnostics(const double* data, size_t n,
                                                                      const double* thresholds, size_t n_thresholds,
                                                                      double confidence,
                                                                      datamunge_stats_ThresholdDiagnostic** out,
                                                                      size_t* out_size);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_GPD_H */
