/** @file rwm.h
 *  @brief Random-walk Metropolis sampler with dual-averaging step-size adaptation and optional
 *         adaptive (Haario-style) proposal covariance learned during warmup.
 *
 *  With adapt_covariance and at least 8 warmup iterations, draws from the second quarter of
 *  warmup give a shrunk sample covariance (n/(n+5)) S + 1e-3 (5/(n+5)) I whose Cholesky factor
 *  shapes proposals from the warmup midpoint on (step size reset to 2.38/sqrt(d)). The chain uses
 *  an MT19937-64 engine with the library Box-Muller normal and uniform01.
 *
 *  C++: datamunge/bayes/rwm.hpp wraps this API.
 *
 *  Reference: H. Haario, E. Saksman and J. Tamminen (2001), An adaptive Metropolis algorithm,
 *  Bernoulli 7(2), 223-242.
 */
#ifndef DATAMUNGE_BAYES_RWM_H
#define DATAMUNGE_BAYES_RWM_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/optim/function_types.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Sampler settings (C++ defaults: 1000, 1000, 1.0, 0.234, 42, false). */
typedef struct datamunge_bayes_RWMOptions {
  size_t num_samples;        /**< Retained post-warmup iterations. */
  size_t num_warmup;         /**< Adaptation iterations. */
  double initial_step_size;  /**< Initial isotropic scale. */
  double target_accept_rate; /**< Dual-averaging target. */
  uint64_t seed;             /**< MT19937-64 seed. */
  bool adapt_covariance;     /**< Learn a proposal covariance during warmup. */
} datamunge_bayes_RWMOptions;

/** @brief Library-owned draws and diagnostics. Release with datamunge_bayes_RWMResult_free(). */
typedef struct datamunge_bayes_RWMResult {
  double* samples;             /**< sample_count x dim, row-major. */
  size_t sample_count;         /**< Number of draws. */
  size_t dim;                  /**< Parameter dimension. */
  double accept_rate;          /**< Acceptances / (warmup + samples). */
  double final_step_size;      /**< Step size after warmup. */
  double* proposal_covariance; /**< dim x dim learned covariance, or NULL when not adapted. */
} datamunge_bayes_RWMResult;

/** @brief Releases a result and zeroes it (NULL is accepted).
 *  @param r The result. */
DATAMUNGE_C_API void datamunge_bayes_RWMResult_free(datamunge_bayes_RWMResult* r);

/** @brief Runs the sampler.
 *  @param options Settings.
 *  @param log_posterior Log density callback table.
 *  @param initial_params Starting point of @p dim values.
 *  @param dim Parameter dimension.
 *  @param out Receives the result.
 *  @return DATAMUNGE_OK; DATAMUNGE_RUNTIME_ERROR when the adapted covariance is not positive
 *          definite; a callback's own failure status; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_bayes_rwm_sample(const datamunge_bayes_RWMOptions* options,
                                                            datamunge_optim_ArbitraryFunction log_posterior,
                                                            const double* initial_params, size_t dim,
                                                            datamunge_bayes_RWMResult* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_BAYES_RWM_H */
