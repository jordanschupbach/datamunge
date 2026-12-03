/** @file psis_loo.h
 *  @brief Pareto-smoothed importance sampling (PSIS), approximate leave-one-out cross-validation
 *         (PSIS-LOO), paired model comparison and LOO probability integral transforms, as the R
 *         package loo (Vehtari, Gelman and Gabry 2017; Vehtari et al. 2024).
 *
 *  Log-likelihood matrices are passed as row pointers (draws) with their lengths (observations).
 *
 *  C++: datamunge/bayes/psis_loo.hpp wraps this API.
 */
#ifndef DATAMUNGE_BAYES_PSIS_LOO_H
#define DATAMUNGE_BAYES_PSIS_LOO_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Smoothed importance weights. Release with datamunge_bayes_ParetoSmoothedWeights_free(). */
typedef struct datamunge_bayes_ParetoSmoothedWeights {
  double* log_weights;          /**< Smoothed, truncated log weights normalised to sum to 1 (size entries). */
  size_t size;                  /**< Number of draws. */
  double pareto_k;              /**< Fitted generalized Pareto shape (infinite if not fitted). */
  size_t tail_length;           /**< Largest weights replaced by Pareto quantiles. */
  double effective_sample_size; /**< r_eff / sum of squared normalised weights. */
  double pareto_sigma;          /**< Fitted tail scale for ratios over the largest ratio (NaN if not fitted). */
  double tail_cutoff;           /**< Tail threshold over the largest ratio (NaN if not fitted). */
} datamunge_bayes_ParetoSmoothedWeights;

/** @brief PSIS of one vector of log importance ratios (loo::psis 2.9).
 *  @param log_ratios Finite log ratios.  @param size Number of draws, at least two.
 *  @param relative_efficiency Positive finite r_eff.
 *  @param out Receives the weights (zeroed on failure).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("pareto_smoothed_importance_sampling: need at
 *          least two draws", "...: r_eff must be positive", "...: log ratios must be finite") or
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_bayes_pareto_smoothed_importance_sampling(
    const double* log_ratios, size_t size, double relative_efficiency, datamunge_bayes_ParetoSmoothedWeights* out);

/** @brief Releases the weights of @p weights (NULL allowed) and zeroes it. */
DATAMUNGE_C_API void datamunge_bayes_ParetoSmoothedWeights_free(datamunge_bayes_ParetoSmoothedWeights* weights);

/** @brief Reliability threshold min(1 - 1/log10(S), 0.7) for k-hat.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("pareto_k_threshold: need at least two draws"). */
DATAMUNGE_C_API datamunge_status datamunge_bayes_pareto_k_threshold(size_t draws, double* out);

/** @brief One observation's PSIS-LOO contribution. */
typedef struct datamunge_bayes_PsisLooPoint {
  double elpd;                  /**< log p(y_i | y_-i) estimated by PSIS. */
  double effective_parameters;  /**< lpd_i - elpd_i. */
  double pareto_k;              /**< k-hat of the observation's ratios. */
  double effective_sample_size; /**< PSIS effective sample size. */
} datamunge_bayes_PsisLooPoint;

/** @brief PSIS-LOO totals. Release with datamunge_bayes_PsisLooResult_free(). */
typedef struct datamunge_bayes_PsisLooResult {
  double elpd_loo;                        /**< Sum of the pointwise elpd. */
  double se_elpd_loo;                     /**< sqrt(n) times the SD of the pointwise elpd. */
  double p_loo;                           /**< lpd - elpd_loo. */
  double se_p_loo;                        /**< Standard error of p_loo. */
  double looic;                           /**< -2 elpd_loo. */
  double se_looic;                        /**< 2 se_elpd_loo. */
  double lpd;                             /**< Sum of in-sample log pointwise predictive densities. */
  double k_threshold;                     /**< pareto_k_threshold() of the draw count. */
  size_t high_k;                          /**< Observations with k-hat above the threshold. */
  datamunge_bayes_PsisLooPoint* pointwise; /**< Contributions in observation order. */
  size_t pointwise_size;                  /**< Number of observations. */
} datamunge_bayes_PsisLooResult;

/** @brief Approximate leave-one-out cross-validation by PSIS (loo::loo).
 *  @param log_likelihood Row pointers, one row of observations per draw.
 *  @param sizes Row lengths.  @param draws Number of rows (at least two).
 *  @param relative_efficiency One r_eff per observation, or NULL / size 0 for 1.
 *  @param relative_efficiency_size Its length.
 *  @param out Receives the result (zeroed on failure).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("psis_loo: need at least two draws and one
 *          observation", "psis_loo: ragged log-likelihood rows", "psis_loo: log likelihoods must be
 *          finite", "psis_loo: one r_eff per observation is required", or a PSIS r_eff message) or
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_bayes_psis_loo(const double* const* log_likelihood, const size_t* sizes,
                                                          size_t draws, const double* relative_efficiency,
                                                          size_t relative_efficiency_size,
                                                          datamunge_bayes_PsisLooResult* out);

/** @brief Releases the pointwise array of @p result (NULL allowed) and zeroes it. */
DATAMUNGE_C_API void datamunge_bayes_PsisLooResult_free(datamunge_bayes_PsisLooResult* result);

/** @brief Paired elpd difference of two fits. */
typedef struct datamunge_bayes_LooComparison {
  double elpd_diff; /**< elpd_loo(second) - elpd_loo(first). */
  double se_diff;   /**< sqrt(n) times the SD of the pointwise differences. */
} datamunge_bayes_LooComparison;

/** @brief Difference in elpd between two fits on the same observations (loo::loo_compare).
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("loo_compare: fits must score the same (at
 *          least two) observations"). */
DATAMUNGE_C_API datamunge_status datamunge_bayes_loo_compare(const datamunge_bayes_PsisLooPoint* first,
                                                             size_t first_size,
                                                             const datamunge_bayes_PsisLooPoint* second,
                                                             size_t second_size, datamunge_bayes_LooComparison* out);

/** @brief LOO-PIT values: PSIS-weighted means of the predictive CDF at each observation, clamped
 *         to [0, 1].
 *  @param log_likelihood Row pointers (draws).  @param sizes Row lengths.  @param draws Rows.
 *  @param predictive_cdf Row pointers of the predictive CDF at y_i per draw.
 *  @param cdf_sizes Their lengths.  @param cdf_draws Number of CDF rows.
 *  @param relative_efficiency Per-observation r_eff or NULL / size 0.
 *  @param relative_efficiency_size Its length.
 *  @param pit Receives one value per observation, allocated with datamunge_alloc() (release with
 *         datamunge_free(); NULL when there are no observations).
 *  @param pit_size Receives the number of observations.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("loo_pit: need matching draws (at least 2)",
 *          "loo_pit: rows differ in length", "loo_pit: one relative efficiency per observation",
 *          or a PSIS message) or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_bayes_loo_pit(const double* const* log_likelihood, const size_t* sizes,
                                                         size_t draws, const double* const* predictive_cdf,
                                                         const size_t* cdf_sizes, size_t cdf_draws,
                                                         const double* relative_efficiency,
                                                         size_t relative_efficiency_size, double** pit,
                                                         size_t* pit_size);

DATAMUNGE_C_END

#endif /* DATAMUNGE_BAYES_PSIS_LOO_H */
