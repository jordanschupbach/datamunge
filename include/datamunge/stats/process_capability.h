/** @file process_capability.h
 *  @brief Process capability indices (Cp, Cpk, Pp, Ppk, Cpm) with confidence intervals, expected
 *         and observed nonconformance, and the control-chart constants d2 and c4.
 *
 *  C++: datamunge/stats/process_capability.hpp wraps this API.
 */
#ifndef DATAMUNGE_STATS_PROCESS_CAPABILITY_H
#define DATAMUNGE_STATS_PROCESS_CAPABILITY_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Within-subgroup standard deviation estimator. */
typedef enum datamunge_stats_WithinSigma {
  DATAMUNGE_STATS_WITHIN_SIGMA_POOLED_SD = 0,     /**< s_p / c4(d + 1) (Minitab default). */
  DATAMUNGE_STATS_WITHIN_SIGMA_AVERAGE_RANGE = 1, /**< Mean of R_i / d2(n_i). */
  DATAMUNGE_STATS_WITHIN_SIGMA_AVERAGE_SD = 2,    /**< Mean of s_i / c4(n_i). */
  DATAMUNGE_STATS_WITHIN_SIGMA_MOVING_RANGE = 3   /**< Average moving range of span k over d2(k). */
} datamunge_stats_WithinSigma;

/** @brief Options (C++ defaults: no limits (NaN), NaN target, pooled SD, span 2, biased overall SD,
 *  confidence 0.95). */
typedef struct datamunge_stats_CapabilityOptions {
  double lsl;                         /**< Lower specification limit (NaN: none). */
  double usl;                         /**< Upper specification limit (NaN: none). */
  double target;                      /**< Target for Cpm (NaN: midpoint of the limits). */
  datamunge_stats_WithinSigma within; /**< Within-subgroup estimator. */
  size_t moving_range_span;           /**< Span k of the moving range. */
  int unbiased_overall;               /**< Nonzero divides the overall SD by c4(n). */
  double confidence;                  /**< Confidence level of the intervals. */
} datamunge_stats_CapabilityOptions;

/** @brief An index with its confidence interval (all NaN when a needed limit is missing). */
typedef struct datamunge_stats_CapabilityIndex {
  double value; /**< Estimate. */
  double lower; /**< Lower confidence limit. */
  double upper; /**< Upper confidence limit. */
} datamunge_stats_CapabilityIndex;

/** @brief Capability study. */
typedef struct datamunge_stats_ProcessCapability {
  size_t n;                            /**< Observations. */
  size_t subgroups;                    /**< Subgroups. */
  double mean;                         /**< Grand mean. */
  double sigma_within;                 /**< Within (short-term) standard deviation. */
  double sigma_overall;                /**< Overall (long-term) standard deviation. */
  datamunge_stats_CapabilityIndex cp;  /**< (USL - LSL) / (6 sigma_within); chi-square interval. */
  datamunge_stats_CapabilityIndex cpl; /**< (mean - LSL) / (3 sigma_within); Bissell interval. */
  datamunge_stats_CapabilityIndex cpu; /**< (USL - mean) / (3 sigma_within); Bissell interval. */
  datamunge_stats_CapabilityIndex cpk; /**< min(Cpl, Cpu) or the single one-sided index. */
  datamunge_stats_CapabilityIndex pp;  /**< Cp with sigma_overall. */
  datamunge_stats_CapabilityIndex ppl; /**< Cpl with sigma_overall. */
  datamunge_stats_CapabilityIndex ppu; /**< Cpu with sigma_overall. */
  datamunge_stats_CapabilityIndex ppk; /**< Cpk with sigma_overall. */
  datamunge_stats_CapabilityIndex cpm; /**< Taguchi index; Boyles' chi-square interval. */
  double expected_ppm_within;          /**< Normal-theory ppm outside the limits, within sigma. */
  double expected_ppm_overall;         /**< Same with overall sigma. */
  double observed_ppm;                 /**< Observed ppm outside the limits. */
} datamunge_stats_ProcessCapability;

/** @brief Capability from @p group_count subgroups stored consecutively in @p values (group i has
 *         group_sizes[i] values).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("process_capability: need at least one
 *          specification limit", "...: LSL must be below USL", "...: confidence must be in (0, 1)",
 *          "...: empty subgroup", "...: values must be finite", "...: need at least three
 *          observations", "...: this within-SD estimator needs subgroups of size >= 2", "...: invalid
 *          moving-range span", "...: the data show no spread"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_process_capability(const double* values, const size_t* group_sizes,
                                                                   size_t group_count,
                                                                   const datamunge_stats_CapabilityOptions* options,
                                                                   datamunge_stats_ProcessCapability* out);

/** @brief Capability of individual values in time order (the moving-range within estimator is
 *         forced).
 *  @return As datamunge_stats_process_capability(). */
DATAMUNGE_C_API datamunge_status datamunge_stats_process_capability_individuals(
    const double* values, size_t n, const datamunge_stats_CapabilityOptions* options,
    datamunge_stats_ProcessCapability* out);

/** @brief Expected range of @p n standard normals, d2(n), by composite Simpson integration.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("range_constant_d2: n must be at least 2"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_range_constant_d2(size_t n, double* out);

/** @brief Bias constant c4(n) = E[s] / sigma for normal samples of size @p n.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("sd_constant_c4: n must be at least 2"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_sd_constant_c4(size_t n, double* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_PROCESS_CAPABILITY_H */
