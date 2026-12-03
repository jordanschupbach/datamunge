/** @file sbc.h
 *  @brief Simulation-based calibration (Talts et al. 2018): ranks of prior draws among posterior draws,
 *         binned chi-squared and ECDF uniformity tests, and simultaneous ECDF bands for uniform ranks
 *         (Sailynoja, Burkner and Vehtari 2022).
 *
 *  C++: datamunge/bayes/sbc.hpp wraps this API (datamunge::bayes::simulation_based_calibration,
 *  uniform_ecdf_band).
 *
 *  Reference: S. Talts, M. Betancourt, D. Simpson, A. Vehtari and A. Gelman (2018), Validating Bayesian
 *  inference algorithms with simulation-based calibration, arXiv:1804.06788; T. Sailynoja, P.-C. Burkner
 *  and A. Vehtari (2022), Graphical test for discrete uniformity, Statistics and Computing 32, 32.
 */
#ifndef DATAMUNGE_BAYES_SBC_H
#define DATAMUNGE_BAYES_SBC_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/random/random.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Draws one parameter vector from the prior; sets @p theta to callee-owned storage of @p dim
 *         values, valid until the next call.
 *  @param rng The run's source (its engine is a datamunge_random_SplitMix64).
 *  @param user Caller data.
 *  @param[out] theta The draw.
 *  @param[out] dim Its length.
 *  @return DATAMUNGE_OK, or an error that aborts the run. */
typedef datamunge_status (*datamunge_bayes_SbcPriorDraw)(datamunge_random_Source* rng, void* user,
                                                         const double** theta, size_t* dim);

/** @brief Simulates a dataset given @p theta; sets @p data to callee-owned storage valid until the next call.
 *  @param theta Parameters.
 *  @param dim Their number.
 *  @param rng The run's source.
 *  @param user Caller data.
 *  @param[out] data The dataset.
 *  @param[out] size Its length.
 *  @return DATAMUNGE_OK, or an error that aborts the run. */
typedef datamunge_status (*datamunge_bayes_SbcSimulator)(const double* theta, size_t dim,
                                                         datamunge_random_Source* rng, void* user,
                                                         const double** data, size_t* size);

/** @brief Fits the model to @p data and returns posterior draws as @p count rows (callee-owned, valid until
 *         the next call): row k is @p rows[k] with @p row_sizes[k] values.
 *  @param data Dataset.
 *  @param size Its length.
 *  @param rng The run's source.
 *  @param user Caller data.
 *  @param[out] rows Row pointers.
 *  @param[out] row_sizes Row lengths.
 *  @param[out] count Number of draws.
 *  @param[out] failed Set to true to skip this replication as a failed fit (counted in failures).
 *  @return DATAMUNGE_OK, or an error that aborts the run. */
typedef datamunge_status (*datamunge_bayes_SbcFit)(const double* data, size_t size, datamunge_random_Source* rng,
                                                   void* user, const double* const** rows,
                                                   const size_t** row_sizes, size_t* count, bool* failed);

/** @brief Run settings. */
typedef struct datamunge_bayes_SbcOptions {
  size_t replications;     /**< Prior draws N, each with a simulated dataset and a refit. */
  size_t bins;             /**< Histogram bins for the chi-squared test. */
  size_t ecdf_simulations; /**< Uniform-rank simulations used to calibrate the ECDF test. */
  uint64_t seed;           /**< Seed of the run's SplitMix64. */
} datamunge_bayes_SbcOptions;

/** @brief Defaults: 1000 replications, 20 bins, 2000 ECDF simulations, seed 1.
 *  @return The options. */
DATAMUNGE_C_INLINE datamunge_bayes_SbcOptions datamunge_bayes_SbcOptions_default(void) {
  datamunge_bayes_SbcOptions o = {1000, 20, 2000, 1};
  return o;
}

/** @brief Calibration summary of one parameter. */
typedef struct datamunge_bayes_SbcParameter {
  size_t* ranks;               /**< Rank of the true value among the L posterior draws (0..L), per successful fit. */
  size_t rank_count;           /**< Number of ranks. */
  size_t* histogram;           /**< Rank counts in equal-width bins of 0..L. */
  size_t bins;                 /**< Number of bins, min(bins, L + 1). */
  double chi_squared;          /**< Pearson statistic against the exact expected counts. */
  double chi_squared_p_value;  /**< Upper chi-squared(bins - 1) p-value. */
  double ecdf_max_deviation;   /**< max |F_N(z) - z| over the scaled ranks' ECDF. */
  double ecdf_p_value;         /**< Monte Carlo p-value of the deviation. */
  double mean_rank_fraction;   /**< Mean of rank / L. */
} datamunge_bayes_SbcParameter;

/** @brief Run result; release with datamunge_bayes_SbcResult_free(). */
typedef struct datamunge_bayes_SbcResult {
  datamunge_bayes_SbcParameter* parameters; /**< One entry per parameter. */
  size_t parameter_count;                   /**< Number of parameters. */
  size_t posterior_draws;                   /**< L, the number of posterior draws per fit. */
  size_t failures;                          /**< Replications whose fit failed (skipped). */
} datamunge_bayes_SbcResult;

/** @brief Releases @p result's arrays and zeroes it (NULL is ignored).
 *  @param result The result. */
DATAMUNGE_C_API void datamunge_bayes_SbcResult_free(datamunge_bayes_SbcResult* result);

/** @brief Simulation-based calibration: for each replication draws theta, simulates data, fits, and ranks
 *         theta among the draws (ties broken uniformly at random); then binned chi-squared and ECDF tests.
 *  @param prior Prior sampler.
 *  @param simulate Data simulator.
 *  @param fit Posterior fit.
 *  @param user Passed to the three callbacks.
 *  @param options Settings (NULL for the defaults).
 *  @param[out] out The result.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("simulation_based_calibration: need at least two
 *          replications and bins", "simulation_based_calibration: prior draws must share a nonzero dimension",
 *          "simulation_based_calibration: every fit must return the same number of draws",
 *          "simulation_based_calibration: draw dimension differs from the prior"); DATAMUNGE_RUNTIME_ERROR
 *          ("simulation_based_calibration: too few successful fits"); callback and chi-squared errors;
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_bayes_simulation_based_calibration(datamunge_bayes_SbcPriorDraw prior,
                                                                              datamunge_bayes_SbcSimulator simulate,
                                                                              datamunge_bayes_SbcFit fit, void* user,
                                                                              const datamunge_bayes_SbcOptions* options,
                                                                              datamunge_bayes_SbcResult* out);

/** @brief Simultaneous band for the ECDF of @p n uniform values, as ECDF - z at z = k / (K + 1).
 *  Release with datamunge_bayes_EcdfBand_free(). */
typedef struct datamunge_bayes_EcdfBand {
  double* z;     /**< Evaluation points. */
  double* lower; /**< Lower bound of ECDF - z. */
  double* upper; /**< Upper bound of ECDF - z. */
  size_t count;  /**< Number of points K. */
  double gamma;  /**< Pointwise level giving the simultaneous coverage. */
} datamunge_bayes_EcdfBand;

/** @brief Releases @p band's arrays and zeroes it (NULL is ignored).
 *  @param band The band. */
DATAMUNGE_C_API void datamunge_bayes_EcdfBand_free(datamunge_bayes_EcdfBand* band);

/** @brief Simulation-calibrated simultaneous 1 - alpha ECDF band for @p n uniform values.
 *  @param n Sample size (positive).
 *  @param points K, or 0 for min(n, 100).
 *  @param alpha Simultaneous level in (0, 1).
 *  @param simulations Calibration simulations (at least 10).
 *  @param seed SplitMix64 seed.
 *  @param[out] out The band.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("uniform_ecdf_band: need at least one value",
 *          "uniform_ecdf_band: alpha must be in (0, 1)", "uniform_ecdf_band: need at least 10 simulations");
 *          binomial distribution errors; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_bayes_uniform_ecdf_band(size_t n, size_t points, double alpha,
                                                                   size_t simulations, uint64_t seed,
                                                                   datamunge_bayes_EcdfBand* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_BAYES_SBC_H */
