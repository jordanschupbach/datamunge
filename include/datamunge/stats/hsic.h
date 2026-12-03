/** @file hsic.h
 *  @brief Hilbert–Schmidt independence criterion for two or more variables (dHSIC, V-statistic),
 *         with the gamma approximation and a permutation test (as R's dHSIC package).
 *
 *  C++: datamunge/stats/hsic.hpp wraps this API.
 *
 *  References: Gretton et al. (2008), NIPS 20; Pfister, Bühlmann, Schölkopf and Peters (2018),
 *  J. R. Stat. Soc. B 80.
 */
#ifndef DATAMUNGE_STATS_HSIC_H
#define DATAMUNGE_STATS_HSIC_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Kernel used for every variable. */
typedef enum datamunge_stats_HsicKernel {
  DATAMUNGE_STATS_HSIC_GAUSSIAN = 0,       /**< Gaussian kernel, bandwidth by the median heuristic. */
  DATAMUNGE_STATS_HSIC_GAUSSIAN_FIXED = 1, /**< Gaussian kernel with the given bandwidth. */
  DATAMUNGE_STATS_HSIC_DISCRETE = 2        /**< Indicator kernel 1{x = x'}. */
} datamunge_stats_HsicKernel;

/** @brief Options (C++ defaults: gaussian, bandwidth 1, scale 1, no permutations, seed 1). */
typedef struct datamunge_stats_HsicOptions {
  datamunge_stats_HsicKernel kernel; /**< Kernel. */
  double bandwidth;                  /**< Bandwidth for the fixed Gaussian kernel. */
  double bandwidth_scale;            /**< Multiplier on each median-heuristic bandwidth. */
  size_t permutations;               /**< Permutation replicates (0: gamma approximation only). */
  uint64_t seed;                     /**< SplitMix64 seed of the permutations. */
} datamunge_stats_HsicOptions;

/** @brief dHSIC statistic and tests (the bandwidths are returned separately). */
typedef struct datamunge_stats_Hsic {
  size_t n;                   /**< Sample size. */
  double statistic;           /**< V-statistic dHSIC. */
  double scaled_statistic;    /**< n * statistic. */
  double gamma_shape;         /**< Shape of the moment-matched gamma null. */
  double gamma_scale;         /**< Scale of the gamma null. */
  double gamma_p_value;       /**< Gamma-approximation p-value. */
  double permutation_p_value; /**< (1 + #{replicates >= observed}) / (B + 1); NaN without a test. */
  size_t permutations;        /**< Replicates used. */
} datamunge_stats_Hsic;

/** @brief dHSIC of @p d variables (observations in rows, equal row counts).
 *  @param bandwidths Receives @p d Gaussian bandwidths (NaN for the discrete kernel).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("hsic: need at least two variables", "hsic:
 *          variables need the same number of rows", "hsic: values must be finite", "hsic: need n >= 2d
 *          observations", "hsic: bandwidth and bandwidth_scale must be positive") or
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_hsic(const datamunge_cmat_f64* variables, size_t d,
                                                     const datamunge_stats_HsicOptions* options, double* bandwidths,
                                                     datamunge_stats_Hsic* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_HSIC_H */
