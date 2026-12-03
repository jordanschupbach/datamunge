/** @file diagnostics.h
 *  @brief MCMC convergence diagnostics and posterior summaries: effective sample size (Geyer,
 *         rank-normalized bulk/tail, quantile and local), split and rank-normalized R-hat,
 *         E-BFMI, posterior summaries, density histograms, WAIC and highest-density intervals.
 *
 *  A set of chains is passed as row pointers plus row lengths (`chains`, `sizes`, `count`):
 *  one row of draws of a single scalar parameter per chain. Row-per-draw sample matrices use
 *  the same form (one row per draw, one column per parameter).
 *
 *  Errors are reported with the C++ messages, e.g. "effective_sample_size: no chains",
 *  "split_rhat: chains need at least 4 draws", "rank_normalized_rhat: draws must be finite".
 *
 *  C++: datamunge/bayes/diagnostics.hpp wraps this API.
 *
 *  References: Gelman et al. (2013), Bayesian Data Analysis, 3rd ed., sections 11.4-11.5;
 *  Vehtari et al. (2021), https://doi.org/10.1214/20-BA1221; Betancourt (2016), Diagnosing
 *  suboptimal cotangent disintegrations in Hamiltonian Monte Carlo; Vehtari, Gelman and Gabry
 *  (2017), https://doi.org/10.1007/s11222-016-9696-4; Chen and Shao (1999),
 *  doi:10.1080/10618600.1999.10474802.
 */
#ifndef DATAMUNGE_BAYES_DIAGNOSTICS_H
#define DATAMUNGE_BAYES_DIAGNOSTICS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Column @p index of row-per-draw samples.
 *  @param samples Row pointers, one row per draw.  @param sizes Row lengths.
 *  @param count Number of rows.  @param index Parameter index.
 *  @param out Buffer of @p count values receiving the column.
 *  @return DATAMUNGE_OK or DATAMUNGE_OUT_OF_RANGE (a row shorter than index + 1; message as
 *          std::vector::at). */
DATAMUNGE_C_API datamunge_status datamunge_bayes_draws_of(const double* const* samples, const size_t* sizes,
                                                          size_t count, size_t index, double* out);

/** @brief Componentwise mean of row-per-draw samples.
 *  @param samples Row pointers.  @param sizes Row lengths.  @param count Number of rows.
 *  @param out Buffer of sizes[0] values (unused when count is 0).
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("draws_mean: no draws",
 *          "draws_mean: ragged draws"). */
DATAMUNGE_C_API datamunge_status datamunge_bayes_draws_mean(const double* const* samples, const size_t* sizes,
                                                            size_t count, double* out);

/** @brief Sample covariance (divisor n - 1) of row-per-draw samples.
 *  @param samples Row pointers.  @param sizes Row lengths.  @param count Number of rows.
 *  @param out Receives a library-allocated row-major d x d matrix (release with datamunge_free);
 *         NULL on failure.
 *  @param dimension Receives d.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("draws_covariance: need at least 2 draws",
 *          or a draws_mean message) or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_bayes_draws_covariance(const double* const* samples, const size_t* sizes,
                                                                  size_t count, double** out, size_t* dimension);

/** @brief Multi-chain effective sample size (Geyer's initial monotone sequence estimator).
 *  @param chains Row pointers, one chain per row.  @param sizes Chain lengths.
 *  @param count Number of chains (at least one; equal lengths of at least 4 draws).
 *  @param out Receives the estimate (M N when the pooled variance is not positive).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT (empty, short or ragged chains) or
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_bayes_effective_sample_size(const double* const* chains,
                                                                       const size_t* sizes, size_t count,
                                                                       double* out);

/** @brief Split R-hat (potential scale reduction, BDA3 section 11.4).
 *  @param chains Row pointers.  @param sizes Chain lengths.  @param count Number of chains.
 *  @param out Receives split R-hat (1 when the within-chain variance is not positive).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_bayes_split_rhat(const double* const* chains, const size_t* sizes,
                                                            size_t count, double* out);

/** @brief Location and scale components of rank-normalized split R-hat. */
typedef struct datamunge_bayes_RankNormalizedRhat {
  double rank_normalized; /**< R-hat of normal scores of pooled split-chain ranks. */
  double folded;          /**< R-hat of normal scores of absolute deviations from the pooled median. */
  double maximum;         /**< Larger component, or NaN if either component is undefined. */
} datamunge_bayes_RankNormalizedRhat;

/** @brief Rank-normalized and folded split R-hat (Vehtari et al. 2021).
 *  @param chains Row pointers.  @param sizes Chain lengths.
 *  @param count Number of chains (equal lengths of at least 4 finite draws).
 *  @param out Receives the components.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT (invalid or nonfinite chains) or
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_bayes_rank_normalized_rhat(const double* const* chains,
                                                                      const size_t* sizes, size_t count,
                                                                      datamunge_bayes_RankNormalizedRhat* out);

/** @brief Rank-normalized bulk ESS and quantile-specific tail ESS. */
typedef struct datamunge_bayes_BulkTailEffectiveSampleSize {
  double bulk;       /**< Effective sample size of rank-normalized split chains. */
  double lower_tail; /**< Effective sample size for the lower quantile indicator. */
  double upper_tail; /**< Effective sample size for the upper quantile indicator. */
  double tail;       /**< Smaller tail estimate, or NaN if either tail estimate is undefined. */
} datamunge_bayes_BulkTailEffectiveSampleSize;

/** @brief Bulk and tail effective sample sizes over split chains.
 *  @param chains Row pointers.  @param sizes Chain lengths.
 *  @param count Number of chains (equal lengths of at least 6 finite draws).
 *  @param tail_probability Lower tail probability in (0, 0.5).
 *  @param out Receives the estimates.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT (invalid chains or tail probability),
 *          DATAMUNGE_LENGTH_ERROR (FFT padding exceeds the size limit) or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_bayes_bulk_tail_effective_sample_size(
    const double* const* chains, const size_t* sizes, size_t count, double tail_probability,
    datamunge_bayes_BulkTailEffectiveSampleSize* out);

/** @brief Energy Bayesian fraction of missing information (Betancourt 2016).
 *  @param energy Per-draw Hamiltonians.  @param n Their number.  @param out Receives E-BFMI.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("energy_bfmi: need at least 2 energies",
 *          "energy_bfmi: energy is constant"). */
DATAMUNGE_C_API datamunge_status datamunge_bayes_energy_bfmi(const double* energy, size_t n, double* out);

/** @brief One-parameter posterior summary across chains. */
typedef struct datamunge_bayes_PosteriorSummary {
  double mean; /**< Posterior mean. */
  double sd;   /**< Posterior standard deviation. */
  double q05;  /**< 5% quantile. */
  double q50;  /**< Median. */
  double q95;  /**< 95% quantile. */
  double mcse; /**< Monte Carlo standard error of the mean, sd / sqrt(ess). */
  double ess;  /**< Effective sample size of the pooled chains. */
  double rhat; /**< Split R-hat of the chains. */
} datamunge_bayes_PosteriorSummary;

/** @brief Mean, sd, type-7 5/50/95% quantiles, MCSE, ESS and split R-hat of one parameter.
 *  @param chains Row pointers.  @param sizes Chain lengths.  @param count Number of chains.
 *  @param out Receives the summary.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT (as effective_sample_size, with prefix
 *          "summarize_draws") or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_bayes_summarize_draws(const double* const* chains, const size_t* sizes,
                                                                 size_t count, datamunge_bayes_PosteriorSummary* out);

/** @brief A histogram scaled as a probability density. Release with datamunge_bayes_DensityHistogram_free(). */
typedef struct datamunge_bayes_DensityHistogram {
  double* centers; /**< Bin centres (library-allocated, @c bins values). */
  double* density; /**< Density per bin: count / (total draws x bin width) (library-allocated). */
  size_t bins;     /**< Number of bins. */
  double width;    /**< Common bin width. */
} datamunge_bayes_DensityHistogram;

/** @brief Equal-width density histogram of draws over [lo, hi]; draws outside still count in the total.
 *  @param draws Draws.  @param n Their number.  @param lo Left edge.  @param hi Right edge.
 *  @param bins Number of bins.  @param out Receives the histogram (zeroed on failure).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("posterior_histogram: need draws, hi > lo
 *          and bins >= 1"), DATAMUNGE_LENGTH_ERROR (bins beyond the vector size limit) or
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_bayes_posterior_histogram(const double* draws, size_t n, double lo,
                                                                     double hi, size_t bins,
                                                                     datamunge_bayes_DensityHistogram* out);

/** @brief Releases the arrays of @p histogram (NULL allowed) and zeroes it. */
DATAMUNGE_C_API void datamunge_bayes_DensityHistogram_free(datamunge_bayes_DensityHistogram* histogram);

/** @brief One observation's contribution to WAIC. */
typedef struct datamunge_bayes_WaicPoint {
  double log_predictive_density; /**< Log of the posterior mean likelihood for this observation. */
  double effective_parameters;   /**< Sample variance of the observation's log likelihood across draws. */
  double elpd;                   /**< Log predictive density minus the effective parameter contribution. */
} datamunge_bayes_WaicPoint;

/** @brief Summed WAIC scores and their observation-level contributions.
 *  Release with datamunge_bayes_WaicResult_free(). */
typedef struct datamunge_bayes_WaicResult {
  double log_predictive_density;       /**< Sum of the log predictive densities. */
  double effective_parameters;         /**< Sum of the effective parameter contributions. */
  double elpd;                         /**< Expected log pointwise predictive density. */
  double waic;                         /**< Deviance-scale score, -2 elpd. */
  datamunge_bayes_WaicPoint* pointwise; /**< Contributions in observation order (library-allocated). */
  size_t pointwise_size;               /**< Number of observations. */
} datamunge_bayes_WaicResult;

/** @brief Variance-based WAIC with long double accumulation.
 *  @param log_likelihood Row pointers, one row of observations per draw.  @param sizes Row lengths.
 *  @param draws Number of rows (at least two).  @param out Receives the result (zeroed on failure).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("waic: need at least two draws and one
 *          observation", "waic: log likelihood rows must have equal length", "waic: log
 *          likelihoods must be finite"), DATAMUNGE_OVERFLOW ("waic: score exceeds double range")
 *          or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_bayes_waic(const double* const* log_likelihood, const size_t* sizes,
                                                      size_t draws, datamunge_bayes_WaicResult* out);

/** @brief Releases the pointwise array of @p result (NULL allowed) and zeroes it. */
DATAMUNGE_C_API void datamunge_bayes_WaicResult_free(datamunge_bayes_WaicResult* result);

/** @brief Shortest interval containing ceil(mass n) of the sorted draws (Chen and Shao).
 *  @param draws Draws (at least 2, finite).  @param n Their number.  @param mass Share in (0, 1).
 *  @param out Receives {lower, upper}.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_bayes_highest_density_interval(const double* draws, size_t n,
                                                                          double mass, double out[2]);

/** @brief ESS of the indicator I(theta <= q_p) over split chains (Vehtari et al. 2021, section 4.3).
 *  @param chains Row pointers.  @param sizes Chain lengths.  @param count Number of chains.
 *  @param p Probability in (0, 1).  @param out Receives the estimate.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_bayes_quantile_effective_sample_size(const double* const* chains,
                                                                                const size_t* sizes, size_t count,
                                                                                double p, double* out);

/** @brief ESS of the indicator I(q_p1 < theta <= q_p2) over split chains (local efficiency).
 *  @param chains Row pointers.  @param sizes Chain lengths.  @param count Number of chains.
 *  @param p1 Lower probability in [0, 1).  @param p2 Upper probability in (p1, 1].
 *  @param out Receives the estimate.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_bayes_local_effective_sample_size(const double* const* chains,
                                                                             const size_t* sizes, size_t count,
                                                                             double p1, double p2, double* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_BAYES_DIAGNOSTICS_H */
