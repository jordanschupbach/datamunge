/** @file robust_summary.h
 *  @brief Sample quantiles, quantile intervals, ECDF bands and robust location/scale summaries.
 *
 *  C++: datamunge/stats/robust_summary.hpp wraps this API. Every function reports invalid input through its
 *  status: the shared sample and confidence checks, the messages documented below, and
 *  "robust summary: result overflow" when a widened result exceeds the double range.
 */
#ifndef DATAMUNGE_STATS_ROBUST_SUMMARY_H
#define DATAMUNGE_STATS_ROBUST_SUMMARY_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Hyndman-Fan quantiles of types 1-9 at each probability.
 *  @param out np results.  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("quantile: probability must be in
 *          [0, 1]", "sample_quantiles: type must be in [1, 9]"), DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_sample_quantiles(const double* values, size_t n,
                                                                  const double* probabilities, size_t np, int type,
                                                                  double* out);

/** @brief Weighted inverse-ECDF quantiles (smallest value whose cumulative share reaches p).
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("weighted_empirical_quantiles: values and weights must
 *          match", "...: invalid weight", "...: need a positive weight"), DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_weighted_empirical_quantiles(const double* values, size_t n,
                                                                              const double* weights, size_t nw,
                                                                              const double* probabilities,
                                                                              size_t np, double* out);

/** @brief Harrell-Davis beta-weighted quantiles.
 *  @return DATAMUNGE_OK, a beta_cdf error, DATAMUNGE_INVALID_ARGUMENT ("harrell_davis_quantiles: could not resolve
 *          beta weights") or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_harrell_davis_quantiles(const double* values, size_t n,
                                                                         const double* probabilities, size_t np,
                                                                         double* out);

/** @brief Distribution-free order-statistic interval (C++ ExactQuantileInterval). */
typedef struct datamunge_stats_ExactQuantileInterval {
  double lower;      /**< Lower bound, possibly -inf. */
  double upper;      /**< Upper bound, possibly +inf. */
  size_t lower_rank; /**< One-based lower order statistic, or 0. */
  size_t upper_rank; /**< One-based upper order statistic, or n + 1. */
  double coverage;   /**< Exact continuous coverage. */
} datamunge_stats_ExactQuantileInterval;

/** @brief Equal-tailed exact quantile interval.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("exact_quantile_interval: probability must be in (0, 1)"), a
 *          binomial error or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_exact_quantile_interval(
    const double* values, size_t n, double probability, double confidence_level,
    datamunge_stats_ExactQuantileInterval* out);

/** @brief One ECDF band point (C++ EmpiricalCdfPoint). */
typedef struct datamunge_stats_EmpiricalCdfPoint {
  double x;     /**< Evaluation point. */
  double cdf;   /**< Fraction of observations <= x. */
  double lower; /**< Lower bound clipped to [0, 1]. */
  double upper; /**< Upper bound clipped to [0, 1]. */
} datamunge_stats_EmpiricalCdfPoint;

/** @brief Dvoretzky-Kiefer-Wolfowitz simultaneous ECDF band. */
typedef struct datamunge_stats_EmpiricalCdfBand {
  datamunge_stats_EmpiricalCdfPoint* knots; /**< Right-hand values at distinct observations (datamunge_alloc). */
  size_t count;                             /**< Number of knots. */
  double half_width;                        /**< Unclipped half-width. */
} datamunge_stats_EmpiricalCdfBand;

/** @brief Builds a band (left empty on failure).  @return DATAMUNGE_OK, a check error or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_EmpiricalCdfBand_build(const double* values, size_t n,
                                                                        double confidence_level,
                                                                        datamunge_stats_EmpiricalCdfBand* out);
/** @brief Releases the knots and zeroes @p band (accepts NULL). */
DATAMUNGE_C_API void datamunge_stats_EmpiricalCdfBand_clear(datamunge_stats_EmpiricalCdfBand* band);
/** @brief The band point at @p x with ECDF value @p cdf. */
DATAMUNGE_C_API datamunge_stats_EmpiricalCdfPoint datamunge_stats_EmpiricalCdfBand_point(
    const datamunge_stats_EmpiricalCdfBand* band, double x, double cdf);
/** @brief The band at @p x.  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("EmpiricalCdfBand: query cannot
 *          be NaN"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_EmpiricalCdfBand_evaluate(const datamunge_stats_EmpiricalCdfBand* band,
                                                                           double x,
                                                                           datamunge_stats_EmpiricalCdfPoint* out);

/** @brief scale * median |x - center| (center NULL for the sample median).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("median_absolute_deviation: finite center and nonnegative
 *          scale required"), the overflow error or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_median_absolute_deviation(const double* values, size_t n,
                                                                           const double* center, double scale,
                                                                           double* out);

/** @brief Trimmed and winsorized summaries (C++ TrimmedSummary). */
typedef struct datamunge_stats_TrimmedSummary {
  double trimmed_mean;        /**< Mean of the retained values. */
  double winsorized_mean;     /**< Mean of the winsorized data. */
  double winsorized_variance; /**< Sample variance of the winsorized data. */
} datamunge_stats_TrimmedSummary;

/** @brief Symmetric trimming of floor(fraction * n) values per tail.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("trimmed_summary: fraction must be in [0, 0.5)"), the overflow
 *          error or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_trimmed_summary(const double* values, size_t n, double fraction,
                                                                 datamunge_stats_TrimmedSummary* out);

/** @brief Huber's proposal 2 joint location and scale (C++ HuberLocationScale). */
typedef struct datamunge_stats_HuberLocationScale {
  double location;        /**< Center. */
  double scale;           /**< Normal-calibrated spread. */
  double tuning_constant; /**< Cutoff in scale units. */
  size_t iterations;      /**< Updates applied. */
  int converged;          /**< Whether both updates were small. */
} datamunge_stats_HuberLocationScale;

/** @brief Fits Huber location and scale (C++ defaults 1.5, 1e-8, 200).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("huber_location_scale: invalid tuning, tolerance or
 *          iteration count"), the overflow error or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_huber_location_scale(const double* values, size_t n,
                                                                      double tuning_constant, double tolerance,
                                                                      size_t max_iterations,
                                                                      datamunge_stats_HuberLocationScale* out);

/** @brief Rousseeuw-Croux Qn scale.  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("qn_scale: distance rank
 *          overflow"), the overflow error or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_qn_scale(const double* values, size_t n, int finite_correction,
                                                          double* out);
/** @brief Rousseeuw-Croux Sn scale.  @return DATAMUNGE_OK, the overflow error or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_sn_scale(const double* values, size_t n, int finite_correction,
                                                          double* out);

/** @brief Empirical likelihood ratio test of a mean (C++ EmpiricalLikelihoodMeanTest without weights). */
typedef struct datamunge_stats_EmpiricalLikelihoodMeanTest {
  double statistic; /**< -2 log likelihood ratio. */
  double p_value;   /**< Chi-squared(1) upper tail. */
} datamunge_stats_EmpiricalLikelihoodMeanTest;

/** @brief Tests mean == @p null_mean.
 *  @param weights NULL, or n slots receiving the profile probabilities in observation order.
 *  @param weight_count Receives n inside the hull or 0 (may be NULL).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("empirical likelihood: null mean must be finite",
 *          "empirical likelihood: nonconstant sample required") or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_empirical_likelihood_mean_test(
    const double* values, size_t n, double null_mean, datamunge_stats_EmpiricalLikelihoodMeanTest* out,
    double* weights, size_t* weight_count);

/** @brief Empirical likelihood interval for a mean (C++ EmpiricalLikelihoodMeanInterval). */
typedef struct datamunge_stats_EmpiricalLikelihoodMeanInterval {
  double estimate; /**< Sample mean. */
  double lower;    /**< Lower bound. */
  double upper;    /**< Upper bound. */
  double cutoff;   /**< Chi-squared(1) critical value. */
} datamunge_stats_EmpiricalLikelihoodMeanInterval;

/** @brief Inverts the likelihood ratio test by bisection.
 *  @return DATAMUNGE_OK, a check or gamma_quantile error, or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_empirical_likelihood_mean_interval(
    const double* values, size_t n, double confidence_level, datamunge_stats_EmpiricalLikelihoodMeanInterval* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_ROBUST_SUMMARY_H */
