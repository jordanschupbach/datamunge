/** @file smc.h
 *  @brief Tempered sequential Monte Carlo sampler with adaptive temperatures, systematic
 *         resampling, random-walk Metropolis moves and a log-evidence estimate.
 *
 *  Particles start from prior draws and move through targets prior x likelihood^phi for
 *  0 = phi_0 < phi_1 < ... = 1. Each step reweights by likelihood^(phi_t - phi_{t-1}) (the next
 *  temperature chosen by bisection so the conditional ESS fraction is target_cess unless a fixed
 *  schedule is given), resamples systematically when the ESS falls below
 *  resample_threshold * N, then runs mcmc_steps Metropolis sweeps with a Gaussian proposal of
 *  scale 2.38 s / sqrt(d) shaped by the weighted particle covariance (Cholesky, with jitter
 *  escalation and an identity fallback); s adapts towards target_acceptance. All randomness comes
 *  from one SplitMix64 engine seeded with @c seed, shared with the prior sampler.
 *
 *  C++: datamunge/bayes/smc.hpp wraps this API.
 *
 *  Reference: P. Del Moral, A. Doucet and A. Jasra (2006), Sequential Monte Carlo samplers,
 *  Journal of the Royal Statistical Society B 68(3), 411-436; Y. Zhou, A. M. Johansen and
 *  J. A. D. Aston (2016), Toward automatic model comparison: an adaptive sequential Monte Carlo
 *  approach, Journal of Computational and Graphical Statistics 25(3), 701-726.
 */
#ifndef DATAMUNGE_BAYES_SMC_H
#define DATAMUNGE_BAYES_SMC_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/optim/function_types.h>
#include <datamunge/random/random.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Proposal shape estimated from the particles. */
typedef enum datamunge_bayes_SmcProposal {
  DATAMUNGE_BAYES_SMC_PROPOSAL_FULL_COVARIANCE = 0, /**< Weighted particle covariance. */
  DATAMUNGE_BAYES_SMC_PROPOSAL_DIAGONAL = 1         /**< Weighted particle variances only. */
} datamunge_bayes_SmcProposal;

/** @brief Draws one prior particle from @p rng, whose engine is the run's
 *         datamunge_random_SplitMix64; sets @p out to callee-owned storage of @p size values,
 *         valid until the next call. */
typedef datamunge_status (*datamunge_bayes_SmcPriorSampler)(datamunge_random_Source* rng, void* user,
                                                            const double** out, size_t* size);

/** @brief Sampler settings (C++ defaults: 1000, 0.5, 0.5, 5, 1.0, 0.3, full covariance, no
 *         schedule, 1000, 1). */
typedef struct datamunge_bayes_SmcOptions {
  size_t particles;            /**< Number of particles N (at least 2). */
  double target_cess;          /**< Conditional ESS fraction kept between temperatures, in (0, 1). */
  double resample_threshold;   /**< Resample when ESS / N falls below this, in [0, 1]. */
  size_t mcmc_steps;           /**< Metropolis sweeps per temperature. */
  double initial_scale;        /**< Initial proposal scale multiplier (positive). */
  double target_acceptance;    /**< Targeted acceptance rate, in (0, 1). */
  int proposal;                /**< A datamunge_bayes_SmcProposal. */
  const double* temperatures;  /**< Fixed increasing schedule ending at 1, or NULL (adaptive). */
  size_t temperature_count;    /**< Length of the schedule (0: adaptive). */
  size_t max_stages;           /**< Limit on adaptive temperatures (positive). */
  uint64_t seed;               /**< SplitMix64 seed of all randomness. */
} datamunge_bayes_SmcOptions;

/** @brief One tempering stage. When resampled, the parent indices of the new particles are
 *         ancestors[ancestors_offset .. ancestors_offset + ancestor_count) of the result. */
typedef struct datamunge_bayes_SmcStage {
  double temperature;      /**< Inverse temperature reached. */
  double log_increment;    /**< log of the weighted mean incremental weight. */
  double ess;              /**< ESS after reweighting, before resampling. */
  bool resampled;          /**< Whether the particles were resampled. */
  double acceptance_rate;  /**< Mean Metropolis acceptance. */
  double scale;            /**< Proposal scale multiplier used. */
  size_t ancestors_offset; /**< Start in the ancestors pool. */
  size_t ancestor_count;   /**< N when resampled, else 0. */
} datamunge_bayes_SmcStage;

/** @brief Library-owned particles and diagnostics. Release with datamunge_bayes_SmcResult_free(). */
typedef struct datamunge_bayes_SmcResult {
  double* particles;            /**< particle_count x dim, row-major. */
  size_t particle_count;        /**< N. */
  size_t dim;                   /**< Parameter dimension. */
  double* log_weights;          /**< Normalised log weights. */
  double* log_likelihoods;      /**< Log likelihood per particle. */
  double log_evidence;          /**< Estimate of log integral prior x likelihood. */
  double ess;                   /**< Final ESS. */
  datamunge_bayes_SmcStage* stages; /**< One per temperature after 0. */
  size_t stage_count;           /**< Number of stages. */
  size_t* ancestors;            /**< Pooled ancestor indices. */
} datamunge_bayes_SmcResult;

/** @brief Releases a result and zeroes it (NULL is accepted).
 *  @param r The result. */
DATAMUNGE_C_API void datamunge_bayes_SmcResult_free(datamunge_bayes_SmcResult* r);

/** @brief Runs the sampler.
 *  @param log_prior Log prior density.
 *  @param log_likelihood Log likelihood.
 *  @param prior_sampler Prior draw callback.
 *  @param prior_user Passed to @p prior_sampler.
 *  @param options Settings.
 *  @param out Receives the result.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("sequential_monte_carlo: bad options",
 *          schedule shape, prior draw dimension); DATAMUNGE_RUNTIME_ERROR (nonfinite prior or
 *          likelihood at a prior draw, too many tempering stages); a callback's own failure
 *          status; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_bayes_sequential_monte_carlo(
    datamunge_optim_ArbitraryFunction log_prior, datamunge_optim_ArbitraryFunction log_likelihood,
    datamunge_bayes_SmcPriorSampler prior_sampler, void* prior_user, const datamunge_bayes_SmcOptions* options,
    datamunge_bayes_SmcResult* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_BAYES_SMC_H */
