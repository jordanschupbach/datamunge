/** @file gibbs.h
 *  @brief Metropolis-within-Gibbs sampler: one Gaussian random-walk update per coordinate per
 *         iteration, with per-coordinate dual-averaging step-size adaptation during warmup.
 *
 *  The chain is driven by an MT19937-64 engine seeded with @c seed; proposals use the library
 *  Box-Muller normal and acceptance the library uniform01 (both through one source).
 *
 *  C++: datamunge/bayes/gibbs.hpp wraps this API.
 *
 *  Reference: G. O. Roberts and J. S. Rosenthal (2009), Examples of adaptive MCMC, Journal of
 *  Computational and Graphical Statistics 18(2), 349-367.
 */
#ifndef DATAMUNGE_BAYES_GIBBS_H
#define DATAMUNGE_BAYES_GIBBS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/optim/function_types.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Sampler settings (C++ defaults: 1000, 1000, {1.0}, 0.44, 42). */
typedef struct datamunge_bayes_GibbsOptions {
  size_t num_samples;                /**< Retained post-warmup iterations. */
  size_t num_warmup;                 /**< Adaptation iterations. */
  const double* initial_step_sizes;  /**< One value (broadcast) or one per coordinate. */
  size_t initial_step_size_count;    /**< Number of initial step sizes. */
  double target_accept_rate;         /**< Dual-averaging target. */
  uint64_t seed;                     /**< MT19937-64 seed. */
} datamunge_bayes_GibbsOptions;

/** @brief Library-owned draws and per-coordinate diagnostics. Release with
 *         datamunge_bayes_GibbsResult_free(). */
typedef struct datamunge_bayes_GibbsResult {
  double* samples;          /**< sample_count x dim, row-major. */
  size_t sample_count;      /**< Number of draws (num_samples). */
  size_t dim;               /**< Parameter dimension. */
  double* accept_rates;     /**< Acceptances / (warmup + samples), per coordinate. */
  double* final_step_sizes; /**< Step size per coordinate after warmup. */
} datamunge_bayes_GibbsResult;

/** @brief Releases a result and zeroes it (NULL is accepted).
 *  @param r The result. */
DATAMUNGE_C_API void datamunge_bayes_GibbsResult_free(datamunge_bayes_GibbsResult* r);

/** @brief Runs the sampler.
 *  @param options Settings.
 *  @param log_posterior Log density callback table.
 *  @param initial_params Starting point of @p dim values.
 *  @param dim Parameter dimension.
 *  @param out Receives the result.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT when the step-size count is neither 1 nor
 *          @p dim; a callback's own failure status; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_bayes_gibbs_sample(const datamunge_bayes_GibbsOptions* options,
                                                              datamunge_optim_ArbitraryFunction log_posterior,
                                                              const double* initial_params, size_t dim,
                                                              datamunge_bayes_GibbsResult* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_BAYES_GIBBS_H */
