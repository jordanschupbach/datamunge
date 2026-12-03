/** @file nuts.h
 *  @brief The No-U-Turn Sampler (Hoffman and Gelman 2014, Algorithm 3: slice variable, recursive
 *         doubling, multinomial-in-slice proposal) with dual-averaging step-size adaptation
 *         during warmup and per-iteration diagnostics.
 *
 *  Momenta are drawn with datamunge_random_normal() and all uniforms with
 *  datamunge_random_uniform01() from a MersenneTwister64 seeded with the options' seed
 *  (chain k of sample_chains uses seed + k).
 *
 *  C++: datamunge/bayes/nuts.hpp (NUTS, NUTSOptions, NUTSResult) wraps this API.
 *
 *  Reference: Hoffman and Gelman (2014), The No-U-Turn Sampler: Adaptively Setting Path Lengths
 *  in Hamiltonian Monte Carlo, JMLR 15, 1593-1623.
 */
#ifndef DATAMUNGE_BAYES_NUTS_H
#define DATAMUNGE_BAYES_NUTS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/optim/function_types.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Sampler settings. */
typedef struct datamunge_bayes_NUTSOptions {
  size_t num_samples;        /**< Retained draws (default 1000). */
  size_t num_warmup;         /**< Adaptation iterations (default 1000). */
  size_t max_tree_depth;     /**< Maximum doublings per iteration (default 10). */
  double initial_step_size;  /**< Starting step size (default 0.1). */
  double target_accept_rate; /**< Dual-averaging target (default 0.8). */
  double max_delta_error;    /**< Divergence threshold on the energy error (default 1000). */
  uint64_t seed;             /**< Engine seed (default 42). */
} datamunge_bayes_NUTSOptions;

/** @brief Draws and diagnostics. Release with datamunge_bayes_NUTSResult_free(). */
typedef struct datamunge_bayes_NUTSResult {
  size_t dim;                 /**< Dimension. */
  size_t sample_count;        /**< num_samples. */
  double* samples;            /**< sample_count x dim draws, row-major. */
  int* divergent;             /**< 1 when the iteration diverged. */
  int* tree_depth;            /**< Doublings per draw. */
  int* n_leapfrog;            /**< Leapfrog steps per draw. */
  double* energy;             /**< Initial Hamiltonian per draw. */
  double* accept_stat;        /**< Mean leaf acceptance per draw. */
  size_t warmup_count;        /**< num_warmup. */
  double* warmup_samples;     /**< warmup_count x dim warmup states, row-major. */
  double* warmup_step_size;   /**< Step size used in each warmup iteration. */
  double* warmup_accept_stat; /**< Acceptance statistic of each warmup iteration. */
  int* warmup_tree_depth;     /**< Doublings of each warmup iteration. */
  double accept_rate;         /**< Mean acceptance statistic over all iterations. */
  double final_step_size;     /**< Step size after the last iteration. */
  size_t num_divergences;     /**< Divergent iterations, warmup included. */
} datamunge_bayes_NUTSResult;

/** @brief The C++ default settings. */
DATAMUNGE_C_API datamunge_bayes_NUTSOptions datamunge_bayes_NUTSOptions_default(void);

/** @brief Releases a result and zeroes it (NULL is ignored). @param r The result. */
DATAMUNGE_C_API void datamunge_bayes_NUTSResult_free(datamunge_bayes_NUTSResult* r);

/** @brief Runs num_warmup + num_samples NUTS iterations from @p initial.
 *  @param options Settings (NULL means the defaults).
 *  @param log_posterior Log density with gradient.
 *  @param initial Start point (@p d values).  @param d Dimension.
 *  @param out Receives the result (zeroed on failure).
 *  @return DATAMUNGE_OK, a leapfrog/Hamiltonian or callback status, or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_bayes_nuts_sample(const datamunge_bayes_NUTSOptions* options,
                                                            const datamunge_optim_DifferentiableFunction* log_posterior,
                                                            const double* initial, size_t d,
                                                            datamunge_bayes_NUTSResult* out);

/** @brief Runs @p num_chains independent chains (chain k seeded with seed + k) from @p initial.
 *  @param options Settings (NULL means the defaults).  @param log_posterior Log density.
 *  @param initial Start point.  @param d Dimension.  @param num_chains At least one.
 *  @param out Receives @p num_chains results (all zeroed on failure).
 *  @return As datamunge_bayes_nuts_sample(), or DATAMUNGE_INVALID_ARGUMENT
 *          ("NUTS::sample_chains: num_chains must be at least 1"). */
DATAMUNGE_C_API datamunge_status datamunge_bayes_nuts_sample_chains(
    const datamunge_bayes_NUTSOptions* options, const datamunge_optim_DifferentiableFunction* log_posterior,
    const double* initial, size_t d, size_t num_chains, datamunge_bayes_NUTSResult* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_BAYES_NUTS_H */
