/** @file reliability.h
 *  @brief Cronbach's alpha with item analysis and intervals, the one-factor ML model (EM) and
 *         McDonald's omega with bootstrap intervals.
 *
 *  C++: datamunge/stats/reliability.hpp wraps this API. Results holding per-item arrays are
 *  library-allocated; release them with the matching _clear().
 */
#ifndef DATAMUNGE_STATS_RELIABILITY_H
#define DATAMUNGE_STATS_RELIABILITY_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Per-item statistics (C++ ItemStatistics). */
typedef struct datamunge_stats_ItemStatistics {
  double mean;             /**< Item mean. */
  double sd;               /**< Item standard deviation (n - 1 divisor). */
  double item_rest;        /**< Corrected item-total correlation. */
  double alpha_if_deleted; /**< Raw alpha of the remaining items (NaN when p = 2). */
} datamunge_stats_ItemStatistics;

/** @brief Cronbach's alpha and intervals (C++ AlphaEstimate). */
typedef struct datamunge_stats_AlphaEstimate {
  size_t n;                  /**< Respondents. */
  size_t items;              /**< Number of items p (length of item_statistics). */
  double alpha;              /**< Raw alpha. */
  double standardized_alpha; /**< Alpha of standardized items. */
  double average_r;          /**< Mean inter-item correlation. */
  double standard_error;     /**< Duhachek-Iacobucci asymptotic standard error. */
  double feldt_lower;        /**< Feldt lower limit. */
  double feldt_upper;        /**< Feldt upper limit. */
  double asymptotic_lower;   /**< alpha - z * standard_error. */
  double asymptotic_upper;   /**< alpha + z * standard_error. */
  datamunge_stats_ItemStatistics* item_statistics; /**< Library-allocated, items entries. */
} datamunge_stats_AlphaEstimate;

/** @brief One-factor ML fit (C++ OneFactorFit). */
typedef struct datamunge_stats_OneFactorFit {
  size_t items;         /**< Number of items p. */
  double* loadings;     /**< Library-allocated loadings (covariance units, positive sum). */
  double* uniquenesses; /**< Library-allocated uniquenesses. */
  double chi_square;    /**< Likelihood-ratio statistic n F_ML. */
  double df;            /**< p(p+1)/2 - 2p. */
  double p_value;       /**< Chi-square p-value (NaN when df <= 0). */
  size_t iterations;    /**< EM iterations. */
  int converged;        /**< Whether the parameter change fell below the tolerance. */
  int heywood;          /**< Whether some uniqueness reached its floor. */
} datamunge_stats_OneFactorFit;

/** @brief Omega options (C++ OmegaOptions). */
typedef struct datamunge_stats_OmegaOptions {
  double confidence; /**< Level of the bootstrap intervals (default 0.95). */
  size_t replicates; /**< Bootstrap replicates (default 1000; 0 skips the intervals). */
  uint64_t seed;     /**< SplitMix64 bootstrap seed (default 1). */
} datamunge_stats_OmegaOptions;

/** @brief McDonald's omega (C++ OmegaEstimate). */
typedef struct datamunge_stats_OmegaEstimate {
  size_t n;                         /**< Respondents. */
  double omega;                     /**< Model-implied omega. */
  double omega_observed;            /**< Observed-variance omega. */
  double alpha;                     /**< Cronbach's alpha of the same data. */
  datamunge_stats_OneFactorFit fit; /**< The one-factor model (owns arrays). */
  size_t replicates;                /**< Bootstrap replicates used. */
  double omega_lower;               /**< Percentile interval for omega (NaN without replicates). */
  double omega_upper;               /**< Upper limit. */
  double alpha_lower;               /**< Percentile interval for alpha. */
  double alpha_upper;               /**< Upper limit. */
} datamunge_stats_OmegaEstimate;

/** @brief Default omega options. */
DATAMUNGE_C_API datamunge_stats_OmegaOptions datamunge_stats_OmegaOptions_default(void);
/** @brief Releases item statistics (NULL-safe). */
DATAMUNGE_C_API void datamunge_stats_AlphaEstimate_clear(datamunge_stats_AlphaEstimate* a);
/** @brief Releases loadings and uniquenesses (NULL-safe). */
DATAMUNGE_C_API void datamunge_stats_OneFactorFit_clear(datamunge_stats_OneFactorFit* f);
/** @brief Releases the embedded fit (NULL-safe). */
DATAMUNGE_C_API void datamunge_stats_OmegaEstimate_clear(datamunge_stats_OmegaEstimate* o);

/** @brief Cronbach's alpha of an n x p item matrix (n >= 3, p >= 2, finite, positive variances).
 *  @return DATAMUNGE_OK, INVALID_ARGUMENT, NO_MEMORY or a distribution error. */
DATAMUNGE_C_API datamunge_status datamunge_stats_cronbach_alpha(datamunge_cmat_f64 data, double confidence,
                                                                datamunge_stats_AlphaEstimate* out);
/** @brief One-factor maximum-likelihood fit of a p x p covariance (p >= 3, positive definite) by EM.
 *  @return DATAMUNGE_OK, INVALID_ARGUMENT or NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_one_factor_fit(datamunge_cmat_f64 covariance, size_t n,
                                                                size_t max_iterations, double tolerance,
                                                                datamunge_stats_OneFactorFit* out);
/** @brief McDonald's omega with percentile bootstrap intervals (options NULL for the defaults).
 *  @return DATAMUNGE_OK, INVALID_ARGUMENT or NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_mcdonald_omega(datamunge_cmat_f64 data,
                                                                const datamunge_stats_OmegaOptions* options,
                                                                datamunge_stats_OmegaEstimate* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_RELIABILITY_H */
