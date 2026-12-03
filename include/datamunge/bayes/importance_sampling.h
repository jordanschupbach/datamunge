/** @file importance_sampling.h
 *  @brief Self-normalized importance sampling with a multivariate Gaussian proposal.
 *
 *  C++: datamunge/bayes/importance_sampling.hpp (ImportanceSamplingOptions, ImportanceSamplingResult,
 *  ImportanceSampling) wraps this API. Draws come from a seeded MersenneTwister64 through
 *  datamunge_random_normal().
 */
#ifndef DATAMUNGE_BAYES_IMPORTANCE_SAMPLING_H
#define DATAMUNGE_BAYES_IMPORTANCE_SAMPLING_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/optim/function_types.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Sampler settings (C++ ImportanceSamplingOptions). */
typedef struct datamunge_bayes_ImportanceSamplingOptions {
  size_t num_samples; /**< Proposal draws (default 1000). */
  uint64_t seed;      /**< Generator seed (default 42). */
} datamunge_bayes_ImportanceSamplingOptions;

/** @brief Library-owned draws and weights. Release with datamunge_bayes_ImportanceSamplingResult_free(). */
typedef struct datamunge_bayes_ImportanceSamplingResult {
  double* samples;               /**< sample_count x dim, row-major. */
  size_t sample_count;           /**< Number of draws. */
  size_t dim;                    /**< Parameter dimension. */
  double* normalized_weights;    /**< sample_count weights summing to one. */
  double effective_sample_size;  /**< 1 / sum of squared weights. */
  double log_evidence;           /**< Log mean importance weight. */
} datamunge_bayes_ImportanceSamplingResult;

/** @brief The C++ defaults (1000 samples, seed 42). */
DATAMUNGE_C_API datamunge_bayes_ImportanceSamplingOptions datamunge_bayes_ImportanceSamplingOptions_default(void);

/** @brief Releases a result and zeroes it (NULL is accepted). */
DATAMUNGE_C_API void datamunge_bayes_ImportanceSamplingResult_free(datamunge_bayes_ImportanceSamplingResult* r);

/** @brief Draws from N(mean, covariance) and weights by exp(log_target - log proposal).
 *  @param options Settings (NULL for defaults).  @param log_target Log target density.
 *  @param proposal_mean d means.  @param d Dimension.
 *  @param covariance_rows Row pointers of the proposal covariance.  @param covariance_sizes Row lengths.
 *  @param covariance_count Row count.  @param out Receives the result (left empty on failure).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("ImportanceSampling::sample: proposal_covariance must be
 *          d x d, matching proposal_mean", "ImportanceSampling::sample: proposal_covariance is not positive
 *          definite"), a callback failure or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_bayes_importance_sample(
    const datamunge_bayes_ImportanceSamplingOptions* options, datamunge_optim_ArbitraryFunction log_target,
    const double* proposal_mean, size_t d, const double* const* covariance_rows, const size_t* covariance_sizes,
    size_t covariance_count, datamunge_bayes_ImportanceSamplingResult* out);

/** @brief Asymptotic efficiency (sqrt(2k^2-1)/k^2)^d of an N(0, k^2 I) proposal for an N(0, I) target (0 when
 *         k^2 <= 1/2).
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("gaussian_importance_efficiency: scale and dimension must
 *          be positive"). */
DATAMUNGE_C_API datamunge_status datamunge_bayes_gaussian_importance_efficiency(double scale, int dimension,
                                                                                double* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_BAYES_IMPORTANCE_SAMPLING_H */
