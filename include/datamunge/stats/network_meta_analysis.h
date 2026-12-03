/** @file network_meta_analysis.h
 *  @brief Contrast-based network meta-analysis by generalised least squares (common and random
 *         effects, design-by-treatment Q decomposition, P-scores) and Monte Carlo rankings.
 *
 *  C++: datamunge/stats/network_meta_analysis.hpp wraps this API. Matrices of a result are
 *  row-major t x t arrays (t = number of treatments) allocated with datamunge_alloc.
 */
#ifndef DATAMUNGE_STATS_NETWORK_META_ANALYSIS_H
#define DATAMUNGE_STATS_NETWORK_META_ANALYSIS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/view.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief One study's contrasts against its first arm (borrowed views; C++ NetworkStudy). */
typedef struct datamunge_stats_NetworkStudy {
  const size_t* treatments;       /**< Treatment index of each arm; the first is the baseline. */
  size_t treatments_size;         /**< Number of arms. */
  const double* effects;          /**< Contrasts treatments[j] versus treatments[0], j = 1..arms-1. */
  size_t effects_size;            /**< Number of contrasts (arms - 1). */
  datamunge_cmat_f64 covariance;  /**< (arms - 1) x (arms - 1) covariance of the contrasts. */
} datamunge_stats_NetworkStudy;

/** @brief Estimators of the common between-study variance. */
typedef enum datamunge_stats_NetworkTauEstimator {
  DATAMUNGE_STATS_NETWORK_TAU_DERSIMONIAN_LAIRD = 0, /**< Method of moments from the network Q. */
  DATAMUNGE_STATS_NETWORK_TAU_REML = 1               /**< Restricted maximum likelihood (Fisher scoring). */
} datamunge_stats_NetworkTauEstimator;

/** @brief Options of datamunge_stats_network_meta_analysis() (C++ NetworkMetaOptions). */
typedef struct datamunge_stats_NetworkMetaOptions {
  size_t reference;                              /**< Reference treatment. */
  datamunge_stats_NetworkTauEstimator estimator; /**< tau2 estimator. */
  double confidence;                             /**< Interval coverage. */
  int larger_is_better;                          /**< Direction for P-scores. */
  size_t max_iterations;                         /**< REML iteration cap. */
  double tolerance;                              /**< REML convergence threshold. */
} datamunge_stats_NetworkMetaOptions;

/** @brief Pairwise relative effects of one model; arrays are owned (datamunge_alloc). */
typedef struct datamunge_stats_NetworkEstimates {
  size_t treatments;      /**< t. */
  double* estimate;       /**< t x t: d_i - d_j. */
  double* standard_error; /**< t x t standard errors. */
  double* lower;          /**< t x t lower confidence limits. */
  double* upper;          /**< t x t upper confidence limits. */
  double* p_value;        /**< t x t two-sided p-values (1 on the diagonal). */
  double* p_scores;       /**< t P-scores. */
} datamunge_stats_NetworkEstimates;

/** @brief Result of datamunge_stats_network_meta_analysis(); release with _clear(). */
typedef struct datamunge_stats_NetworkMetaAnalysis {
  size_t treatments;                       /**< Number of treatments. */
  size_t studies;                          /**< Number of studies. */
  size_t contrasts;                        /**< Number of independent contrasts. */
  size_t designs;                          /**< Number of distinct designs. */
  datamunge_stats_NetworkEstimates common; /**< Common-effect estimates. */
  datamunge_stats_NetworkEstimates random; /**< Random-effects estimates. */
  double q;                                /**< Network Q. */
  double q_df;                             /**< contrasts - (treatments - 1). */
  double q_p_value;                        /**< Its chi-squared p-value (NaN when q_df <= 0). */
  double q_within;                         /**< Heterogeneity within designs. */
  double q_within_df;                      /**< Its degrees of freedom. */
  double q_within_p_value;                 /**< Its p-value. */
  double q_between;                        /**< Inconsistency between designs. */
  double q_between_df;                     /**< Its degrees of freedom. */
  double q_between_p_value;                /**< Its p-value. */
  double tau2;                             /**< Between-study variance. */
  double tau;                              /**< sqrt(tau2). */
  double i2;                               /**< I^2 in percent. */
  size_t iterations;                       /**< REML iterations (0 for DL). */
  int converged;                           /**< Whether REML converged. */
} datamunge_stats_NetworkMetaAnalysis;

/** @brief Default options (reference 0, DerSimonian-Laird, 0.95, larger is better, 1000, 1e-12). */
DATAMUNGE_C_API datamunge_stats_NetworkMetaOptions datamunge_stats_NetworkMetaOptions_default(void);

/** @brief Releases the arrays of @p e (NULL allowed) and zeroes it. */
DATAMUNGE_C_API void datamunge_stats_NetworkEstimates_clear(datamunge_stats_NetworkEstimates* e);

/** @brief Releases both estimate blocks of @p r (NULL allowed). */
DATAMUNGE_C_API void datamunge_stats_NetworkMetaAnalysis_clear(datamunge_stats_NetworkMetaAnalysis* r);

/** @brief Contrasts and their covariance from arm-level estimates and variances.
 *  @param treatments Arm treatments (distinct, at least two).  @param arms Their count.
 *  @param estimates Arm estimates.  @param estimates_size Their count (must equal arms).
 *  @param variances Arm variances (> 0).  @param variances_size Their count (must equal arms).
 *  @param effects Receives arms - 1 contrasts.
 *  @param covariance Receives the (arms - 1) x (arms - 1) row-major covariance.
 *  @return DATAMUNGE_OK or INVALID_ARGUMENT. */
DATAMUNGE_C_API datamunge_status datamunge_stats_network_study_from_arms(const size_t* treatments, size_t arms,
                                                                         const double* estimates,
                                                                         size_t estimates_size,
                                                                         const double* variances,
                                                                         size_t variances_size, double* effects,
                                                                         double* covariance);

/** @brief Fits the common- and random-effects consistency models.
 *  @param studies Studies.  @param count Their number.  @param options Options.
 *  @param out Result (release with datamunge_stats_NetworkMetaAnalysis_clear()).
 *  @return DATAMUNGE_OK; INVALID_ARGUMENT (bad studies or options, non-positive-definite
 *          covariance, disconnected network), a distribution error, or NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_network_meta_analysis(const datamunge_stats_NetworkStudy* studies,
                                                                       size_t count,
                                                                       const datamunge_stats_NetworkMetaOptions* options,
                                                                       datamunge_stats_NetworkMetaAnalysis* out);

/** @brief Monte Carlo rank probabilities, cumulative ranks, SUCRA and mean ranks.
 *
 *  Draws effects against treatment 0 from the normal law implied by the estimates (SplitMix64
 *  seeded with @p seed, Box-Muller normals); ties keep the lower treatment index first.
 *  @param estimate t x t pairwise estimates (t = estimate.rows; column 0 is read).
 *  @param standard_error t x t standard errors.
 *  @param larger_is_better Ranking direction.  @param draws Number of draws (>= 1).
 *  @param seed Seed.
 *  @param probability Receives t x t rank probabilities.  @param cumulative Receives t x t cumulative.
 *  @param sucra Receives t values.  @param mean_rank Receives t values.
 *  @return DATAMUNGE_OK, INVALID_ARGUMENT or NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_network_rankings(datamunge_cmat_f64 estimate,
                                                                  datamunge_cmat_f64 standard_error,
                                                                  int larger_is_better, size_t draws, uint64_t seed,
                                                                  datamunge_mat_f64 probability,
                                                                  datamunge_mat_f64 cumulative, double* sucra,
                                                                  double* mean_rank);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_NETWORK_META_ANALYSIS_H */
