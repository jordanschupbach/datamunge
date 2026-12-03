/** @file nested_sampling.h
 *  @brief Skilling's nested sampling over a uniform box prior with finite constrained random
 *         walks, deterministic prior-mass shrinkage, final live-point mass and weighted posterior.
 *
 *  Draws come from MT19937-64 (seeded with @p seed) through the library samplers: prior and
 *  survivor draws use datamunge_random_uniform01(), walk proposals datamunge_random_normal().
 *
 *  C++: datamunge/algorithms/nested_sampling.hpp wraps this API (nested_sampling,
 *  nested_sampling_trace, nested_sampling_demo_log_likelihood, nested_sampling_demo_log_evidence).
 *
 *  Reference: Skilling (2006), Nested sampling for general Bayesian computation, Bayesian
 *  Analysis 1(4), 833-859.
 */
#ifndef DATAMUNGE_ALGORITHMS_NESTED_SAMPLING_H
#define DATAMUNGE_ALGORITHMS_NESTED_SAMPLING_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Log likelihood: writes log L(point) (finite or -infinity) to @p value. */
typedef datamunge_status (*datamunge_algorithms_NestedLogLikelihood)(const double* point, size_t dim, void* user,
                                                                      double* value);

/** @brief Evidence and weighted posterior. Release with datamunge_algorithms_NestedSamplingResult_free(). */
typedef struct datamunge_algorithms_NestedSamplingResult {
  double log_evidence;       /**< Log evidence (-infinity when all likelihoods are zero). */
  double log_evidence_error; /**< sqrt(information / N). */
  double information;        /**< Clipped information in nats. */
  size_t iterations;         /**< Replacements performed. */
  size_t dim;                /**< Dimension d. */
  size_t sample_count;       /**< Dead points followed by final live points. */
  double* samples;           /**< sample_count rows of d coordinates. */
  double* log_weights;       /**< Normalized log weights (sample_count). */
} datamunge_algorithms_NestedSamplingResult;

/** @brief One walk proposal (coordinates in the trace's proposal_points). */
typedef struct datamunge_algorithms_NestedSamplingProposal {
  size_t iteration;      /**< Replacement index. */
  size_t step;           /**< Walk step. */
  bool in_box;           /**< All coordinates finite and inside the box. */
  bool evaluated;        /**< Whether the callback ran. */
  double log_likelihood; /**< Callback value (0 if not evaluated). */
  bool accepted;         /**< Strict improvement over the threshold. */
} datamunge_algorithms_NestedSamplingProposal;

/** @brief One replacement (vectors in the trace's iteration_vectors: dead point, replacement,
 *  step before, step after, each d values, 4d per iteration). */
typedef struct datamunge_algorithms_NestedSamplingIteration {
  size_t worst;                      /**< First lowest-likelihood live index. */
  size_t survivor;                   /**< Walk start index. */
  double threshold;                  /**< Discarded log likelihood. */
  double replacement_log_likelihood; /**< Replacement value. */
  size_t accepts;                    /**< Accepted proposals. */
  double log_mass_before;            /**< log X before. */
  double log_mass_after;             /**< log X after. */
  double log_shell;                  /**< log(X_before - X_after). */
  double log_weight;                 /**< Dead-point contribution. */
  double log_evidence_dead;          /**< Cumulative dead-point log evidence. */
  double log_remaining_estimate;     /**< Max live log likelihood plus log X. */
  bool strict_replacement;           /**< Replacement exceeds the threshold. */
  bool stop;                         /**< Heuristic stop at this iteration. */
} datamunge_algorithms_NestedSamplingIteration;

/** @brief One final live point (coordinates in the trace's final_points). */
typedef struct datamunge_algorithms_NestedSamplingFinal {
  double log_likelihood;   /**< Final likelihood. */
  double log_prior_weight; /**< log X_final - log N. */
  double log_weight;       /**< Final contribution. */
} datamunge_algorithms_NestedSamplingFinal;

/** @brief Complete history. Release with datamunge_algorithms_NestedSamplingTrace_free(). */
typedef struct datamunge_algorithms_NestedSamplingTrace {
  datamunge_algorithms_NestedSamplingResult result; /**< Weighted result. */
  double* initial_points;          /**< num_live rows of d prior draws. */
  double* initial_log_likelihood;  /**< num_live callback values. */
  size_t initial_count;            /**< Number of initial points. */
  datamunge_algorithms_NestedSamplingProposal* proposals; /**< Proposals in order. */
  double* proposal_points;         /**< d coordinates per proposal. */
  size_t proposal_count;           /**< Number of proposals. */
  datamunge_algorithms_NestedSamplingIteration* iterations; /**< Replacement records. */
  double* iteration_vectors;       /**< 4d values per iteration. */
  size_t iteration_count;          /**< Number of records. */
  datamunge_algorithms_NestedSamplingFinal* final_live; /**< Final live records. */
  double* final_points;            /**< d coordinates per final record. */
  size_t final_count;              /**< Number of final records. */
  size_t likelihood_calls;         /**< Callback invocations. */
  size_t captured_entries;         /**< Admitted history units. */
  bool zero_evidence;              /**< All contributions zero. */
  bool heuristic_stopped;          /**< Heuristic stop happened. */
  double raw_information;          /**< Unclipped information. */
} datamunge_algorithms_NestedSamplingTrace;

/** @brief Runs nested sampling.
 *  @param log_likelihood Callback (NULL is invalid).  @param user Passed to the callback.
 *  @param lo d lower bounds.  @param hi d upper bounds.  @param dim d (>= 1).
 *  @param num_live Live points (>= 2).  @param max_iterations Replacement budget.
 *  @param seed MT19937-64 seed.  @param walk_steps Proposals per replacement (>= 1).
 *  @param remaining_fraction Stop heuristic (0 disables; must be finite and >= 0).
 *  @param out Receives the result (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("nested sampling: invalid complete controls", "nested
 *          sampling: finite positive widths required"); DATAMUNGE_LENGTH_ERROR ("nested sampling: count
 *          overflow", "nested sampling: geometry overflow", "nested sampling: vector geometry");
 *          DATAMUNGE_DOMAIN_ERROR ("nested sampling: callback must return finite or -infinity");
 *          DATAMUNGE_OVERFLOW ("nested sampling: prior draw overflow", "nested sampling: log evidence overflow",
 *          "nested sampling: adaptive proposal scale overflow", "nested sampling: information overflow");
 *          DATAMUNGE_NO_MEMORY; or the callback's status. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_nested_sampling(
    datamunge_algorithms_NestedLogLikelihood log_likelihood, void* user, const double* lo, const double* hi, size_t dim,
    size_t num_live, size_t max_iterations, uint64_t seed, size_t walk_steps, double remaining_fraction,
    datamunge_algorithms_NestedSamplingResult* out);

/** @brief Runs nested sampling with its complete history.
 *  @param log_likelihood Callback.  @param user User data.  @param lo Lower bounds.  @param hi Upper bounds.
 *  @param dim d.  @param num_live Live points.  @param max_iterations Budget.  @param seed Seed.
 *  @param walk_steps Proposals per replacement.  @param max_trace_entries History cap; zero disables it.
 *  @param remaining_fraction Stop heuristic.  @param out Receives the trace (zeroed on failure).
 *  @return As datamunge_algorithms_nested_sampling(), plus DATAMUNGE_LENGTH_ERROR ("nested sampling: capture quota"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_nested_sampling_trace(
    datamunge_algorithms_NestedLogLikelihood log_likelihood, void* user, const double* lo, const double* hi, size_t dim,
    size_t num_live, size_t max_iterations, uint64_t seed, size_t walk_steps, size_t max_trace_entries,
    double remaining_fraction, datamunge_algorithms_NestedSamplingTrace* out);

/** @brief Releases a result and zeroes it (NULL is ignored).  @param result The result. */
DATAMUNGE_C_API void datamunge_algorithms_NestedSamplingResult_free(datamunge_algorithms_NestedSamplingResult* result);

/** @brief Releases a trace and zeroes it (NULL is ignored).  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_NestedSamplingTrace_free(datamunge_algorithms_NestedSamplingTrace* trace);

/** @brief Demo log likelihood -((x-2)^2 + (y+1)^2)/2.
 *  @param point Coordinates.  @param size Must be 2.  @param out Receives the value.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("nested Gaussian: two finite coordinates required"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_nested_sampling_demo_log_likelihood(const double* point,
                                                                                         size_t size, double* out);

/** @brief Exact log evidence of the demo likelihood under the uniform prior on [-10, 10]^2.
 *  @return The log evidence. */
DATAMUNGE_C_API double datamunge_algorithms_nested_sampling_demo_log_evidence(void);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_NESTED_SAMPLING_H */
