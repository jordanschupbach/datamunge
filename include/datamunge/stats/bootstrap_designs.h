/** @file bootstrap_designs.h
 *  @brief Bootstrap resampling designs (stratified, cluster, block, stationary, balanced) and
 *         fitted-null calibration (parametric, wild and Bayesian bootstrap).
 *
 *  Every draw comes from the caller's datamunge_random_Source through the library samplers
 *  (uniform_u64() for indices, bernoulli() for restarts and wild weights, dirichlet_sample() for
 *  Bayesian weights). Variable-size outputs are library-allocated (release with
 *  datamunge_free()).
 *
 *  C++: datamunge/stats/bootstrap_designs.hpp wraps this API.
 */
#ifndef DATAMUNGE_STATS_BOOTSTRAP_DESIGNS_H
#define DATAMUNGE_STATS_BOOTSTRAP_DESIGNS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/random/random.h>
#include <datamunge/stats/hypothesis_test_result.h>
#include <datamunge/stats/resample_types.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Multiplier distribution of the wild bootstrap (C++ WildBootstrapWeight, same values). */
typedef enum datamunge_stats_WildBootstrapWeight {
  DATAMUNGE_STATS_WILD_RADEMACHER = 0, /**< -1 and +1 with probability 1/2. */
  DATAMUNGE_STATS_WILD_MAMMEN     = 1  /**< Mammen's two-point weights (third moment one). */
} datamunge_stats_WildBootstrapWeight;

/** @brief Simulates one response under the fitted null.
 *  @param source The source passed to datamunge_stats_parametric_bootstrap_test() (may be NULL).
 *  @param sample Receives callee-owned values, valid until the next call.  @param n Their count.
 *  @param userdata The pointer given with the callback.
 *  @return DATAMUNGE_OK or a failure that stops the test. */
typedef datamunge_status (*datamunge_stats_BootstrapSimulate)(datamunge_random_Source* source, const double** sample,
                                                              size_t* n, void* userdata);

/** @brief Resamples rows with replacement within each stratum (strata in first-occurrence order,
 *         rows in order; one uniform index per row).
 *  @param strata n labels.  @param out Receives n source rows.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("bootstrap: need at least one row label"),
 *          DATAMUNGE_NO_MEMORY or the source's status. */
DATAMUNGE_C_API datamunge_status datamunge_stats_stratified_bootstrap_indices(const size_t* strata, size_t n,
                                                                              datamunge_random_Source* rng,
                                                                              size_t* out);

/** @brief Draws as many whole clusters as there are clusters, with replacement.
 *  @param indices Receives the rows of the drawn clusters (library-allocated).  @param count Their
 *         number.  @param offsets Receives clusters + 1 offsets (0 first, count last).
 *  @param offset_count Their number.
 *  @return As datamunge_stats_stratified_bootstrap_indices(). */
DATAMUNGE_C_API datamunge_status datamunge_stats_cluster_bootstrap_indices(const size_t* clusters, size_t n,
                                                                           datamunge_random_Source* rng,
                                                                           size_t** indices, size_t* count,
                                                                           size_t** offsets, size_t* offset_count);

/** @brief Moving (or circular) block bootstrap rows of a series.
 *  @param out Receives series_size library-allocated rows.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("block bootstrap: require 1 <= block size <=
 *          series size"), DATAMUNGE_NO_MEMORY or the source's status. */
DATAMUNGE_C_API datamunge_status datamunge_stats_block_bootstrap_indices(size_t series_size, size_t block_size,
                                                                         datamunge_random_Source* rng, int circular,
                                                                         size_t** out);

/** @brief Politis-Romano stationary bootstrap rows (geometric blocks, circular).
 *  @param out Receives series_size library-allocated rows.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("stationary bootstrap: invalid series size or
 *          mean block length"), DATAMUNGE_NO_MEMORY or the source's status. */
DATAMUNGE_C_API datamunge_status datamunge_stats_stationary_bootstrap_indices(size_t series_size,
                                                                              double mean_block_size,
                                                                              datamunge_random_Source* rng,
                                                                              size_t** out);

/** @brief Balanced bootstrap: a Fisher-Yates shuffle of replicates copies of 0..sample_size-1.
 *  @param out Receives replicates x sample_size row-major library-allocated rows.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("balanced bootstrap: positive dimensions
 *          required"), DATAMUNGE_LENGTH_ERROR ("balanced bootstrap: index pool size overflow"),
 *          DATAMUNGE_NO_MEMORY or the source's status. */
DATAMUNGE_C_API datamunge_status datamunge_stats_balanced_bootstrap_indices(size_t sample_size, size_t replicates,
                                                                            datamunge_random_Source* rng,
                                                                            size_t** out);

/** @brief Monte Carlo test: p = (1 + #extreme) / (1 + draws) over refitted simulated statistics.
 *  @param simulate Response simulator (receives @p source).  @param statistic Refit statistic.
 *  @param out Initialized result (statistic observed, parameter1 draws, parameter2 extreme count),
 *         replaced on success.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("hypothesis test: invalid alternative",
 *          "parametric bootstrap: invalid statistic, draw count or callback", the check_sample()
 *          errors of a simulated sample); DATAMUNGE_DOMAIN_ERROR ("parametric bootstrap: nonfinite
 *          refitted statistic"); DATAMUNGE_NO_MEMORY; or a callback's status. */
DATAMUNGE_C_API datamunge_status datamunge_stats_parametric_bootstrap_test(
    double observed, size_t draws, datamunge_stats_BootstrapSimulate simulate, void* simulate_userdata,
    datamunge_stats_SampleStatistic statistic, void* statistic_userdata, datamunge_random_Source* source,
    datamunge_stats_Alternative alternative, datamunge_stats_HypothesisTestResult* out);

/** @brief Wild bootstrap test: responses fma(w_i, residual_i, fitted_i) with w drawn by
 *         bernoulli(P(low)) per observation, calibrated as the parametric bootstrap test.
 *  @return As datamunge_stats_parametric_bootstrap_test(), plus DATAMUNGE_INVALID_ARGUMENT
 *          ("wild bootstrap: unequal lengths for fitted values and residuals", "wild bootstrap:
 *          invalid multiplier distribution"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_wild_bootstrap_test(
    double observed, const double* fitted_null, size_t n_fitted, const double* residuals, size_t n_residuals,
    size_t draws, datamunge_stats_SampleStatistic statistic, void* statistic_userdata, datamunge_random_Source* rng,
    datamunge_stats_WildBootstrapWeight weight, datamunge_stats_Alternative alternative,
    datamunge_stats_HypothesisTestResult* out);

/** @brief Bayesian bootstrap: the functional at flat-Dirichlet weights, @p draws times.
 *  @param out Receives draws library-allocated posterior values.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Bayesian bootstrap: need observations,
 *          posterior draws, and a functional"); DATAMUNGE_DOMAIN_ERROR ("Bayesian bootstrap:
 *          functional must return a finite value"); DATAMUNGE_NO_MEMORY; or a callback/source
 *          status. */
DATAMUNGE_C_API datamunge_status datamunge_stats_bayesian_bootstrap(size_t observations, size_t draws,
                                                                    datamunge_stats_SampleStatistic functional,
                                                                    void* userdata, datamunge_random_Source* rng,
                                                                    double** out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_BOOTSTRAP_DESIGNS_H */
