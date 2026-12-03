/** @file hmc.h
 *  @brief Hamiltonian Monte Carlo with an identity mass matrix, a fixed number of leapfrog steps
 *         and dual-averaging step-size adaptation during warmup; plus a single deterministic
 *         proposal and the exact leapfrog acceptance rate for a Gaussian target.
 *
 *  Momenta are drawn with datamunge_random_normal() and acceptance uniforms with
 *  datamunge_random_uniform01() from a MersenneTwister64 seeded with the options' seed.
 *
 *  C++: datamunge/bayes/hmc.hpp (HMC, hmc_proposal, leapfrog_gaussian_acceptance) wraps this API.
 *
 *  References: Neal (2011), MCMC using Hamiltonian dynamics, Handbook of Markov Chain Monte
 *  Carlo, arXiv:1206.1901; Hoffman and Gelman (2014), The No-U-Turn Sampler, JMLR 15,
 *  Section 3.2 (dual averaging).
 */
#ifndef DATAMUNGE_BAYES_HMC_H
#define DATAMUNGE_BAYES_HMC_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/optim/function_types.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Sampler settings. */
typedef struct datamunge_bayes_HMCOptions {
  size_t num_samples;        /**< Retained draws (default 1000). */
  size_t num_warmup;         /**< Adaptation iterations (default 1000). */
  size_t num_leapfrog_steps; /**< Leapfrog steps per proposal (default 10). */
  double initial_step_size;  /**< Starting step size (default 0.1). */
  double target_accept_rate; /**< Dual-averaging target (default 0.8). */
  uint64_t seed;             /**< Engine seed (default 42). */
} datamunge_bayes_HMCOptions;

/** @brief Draws and summaries. Release with datamunge_bayes_HMCResult_free(). */
typedef struct datamunge_bayes_HMCResult {
  double* samples;        /**< sample_count x dim draws, row-major. */
  size_t sample_count;    /**< num_samples. */
  size_t dim;             /**< Dimension. */
  double accept_rate;     /**< Accepted over all iterations, warmup included. */
  double final_step_size; /**< Step size in use after the last iteration. */
} datamunge_bayes_HMCResult;

/** @brief The C++ default settings. */
DATAMUNGE_C_API datamunge_bayes_HMCOptions datamunge_bayes_HMCOptions_default(void);

/** @brief Releases a result and zeroes it (NULL is ignored). @param r The result. */
DATAMUNGE_C_API void datamunge_bayes_HMCResult_free(datamunge_bayes_HMCResult* r);

/** @brief Runs num_warmup + num_samples HMC iterations from @p initial.
 *  @param options Settings (NULL means the defaults).
 *  @param log_posterior Log density with gradient.
 *  @param initial Start point (@p d values).  @param d Dimension.
 *  @param out Receives the draws (zeroed on failure).
 *  @return DATAMUNGE_OK, a datamunge_bayes_leapfrog_step() / datamunge_bayes_hamiltonian()
 *          status, a callback's status, or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_bayes_hmc_sample(const datamunge_bayes_HMCOptions* options,
                                                           const datamunge_optim_DifferentiableFunction* log_posterior,
                                                           const double* initial, size_t d,
                                                           datamunge_bayes_HMCResult* out);

/** @brief One deterministic trajectory of @p num_steps leapfrog steps (no momentum flip, no
 *         accept/reject).
 *  @param log_posterior Log density with gradient.
 *  @param position Start (@p d values).  @param d Position length.
 *  @param momentum Start momentum (@p p_size values).  @param p_size Momentum length.
 *  @param step_size Positive finite step.  @param num_steps Positive step count.
 *  @param position_out Receives the end position (@p d values).
 *  @param momentum_out Receives the end momentum (@p d values).
 *  @param energy_change Receives final minus initial Hamiltonian.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("HMC proposal requires finite position,
 *          momentum and step size"); a leapfrog/Hamiltonian or callback status. */
DATAMUNGE_C_API datamunge_status datamunge_bayes_hmc_proposal(const datamunge_optim_DifferentiableFunction* log_posterior,
                                                             const double* position, size_t d, const double* momentum,
                                                             size_t p_size, double step_size, size_t num_steps,
                                                             double* position_out, double* momentum_out,
                                                             double* energy_change);

/** @brief Average min(1, exp(-dH)) of @p num_steps leapfrog steps on a N(0, sd^2) target over
 *         @p angles evenly spaced unit-energy starting points.
 *  @param step_size Positive step.  @param num_steps Positive step count.  @param sd Positive
 *         standard deviation.  @param angles At least 8 (C++ default 4096).
 *  @param out Receives the mean acceptance.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("leapfrog_gaussian_acceptance: arguments
 *          must be positive (angles >= 8)"). */
DATAMUNGE_C_API datamunge_status datamunge_bayes_leapfrog_gaussian_acceptance(double step_size, size_t num_steps,
                                                                             double sd, size_t angles, double* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_BAYES_HMC_H */
