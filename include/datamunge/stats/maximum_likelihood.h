/** @file maximum_likelihood.h
 *  @brief General maximum likelihood from per-observation log likelihoods: box-constrained BFGS on
 *         transformed coordinates, observed information, model-based and Huber–White sandwich
 *         covariances.
 *
 *  C++: datamunge/stats/maximum_likelihood.hpp wraps this API.
 */
#ifndef DATAMUNGE_STATS_MAXIMUM_LIKELIHOOD_H
#define DATAMUNGE_STATS_MAXIMUM_LIKELIHOOD_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Log likelihood of observation @p i at @p theta (@p p values) into @p out; a non-OK status
 *  aborts the fit and is returned. */
typedef datamunge_status (*datamunge_stats_ObservationLogLikelihood)(void* user, const double* theta, size_t p,
                                                                    size_t i, double* out);

/** @brief Score (gradient) of observation @p i at @p theta into @p out (@p p values); a non-OK status
 *  aborts the fit and is returned. */
typedef datamunge_status (*datamunge_stats_ObservationScore)(void* user, const double* theta, size_t p, size_t i,
                                                            double* out);

/** @brief Bounds and controls (C++ defaults: no bounds, 500 iterations, 1e-6, step 1e-5). */
typedef struct datamunge_stats_MaximumLikelihoodOptions {
  const double* lower;       /**< NULL, or p lower bounds (-Inf for none). */
  size_t lower_size;         /**< 0 (no bounds) or p. */
  const double* upper;       /**< NULL, or p upper bounds (+Inf for none). */
  size_t upper_size;         /**< 0 (no bounds) or p. */
  size_t max_iterations;     /**< Maximum quasi-Newton iterations. */
  double gradient_tolerance; /**< Max-norm tolerance on the transformed gradient. */
  double relative_step;      /**< Relative finite-difference step in (0, 0.1]. */
} datamunge_stats_MaximumLikelihoodOptions;

/** @brief Fitted model; arrays are library-allocated (release with
 *  datamunge_stats_MaximumLikelihoodFit_clear()). Matrices are row-major. */
typedef struct datamunge_stats_MaximumLikelihoodFit {
  size_t parameters;            /**< p. */
  size_t observations;          /**< n. */
  double* estimate;             /**< p parameters. */
  double log_likelihood;        /**< Total log likelihood at the estimate. */
  double* score_contributions;  /**< n x p per-observation scores. */
  double* observed_information; /**< p x p symmetrized negative Hessian. */
  double* outer_product;        /**< p x p sum of score outer products. */
  double* covariance;           /**< p x p inverse information (NaN when singular). */
  double* robust_covariance;    /**< p x p sandwich covariance (NaN when singular). */
  double* standard_errors;      /**< p square roots of the covariance diagonal (NaN when unavailable). */
  unsigned char* at_bound;      /**< p flags: estimate within 1e-6 (relative) of a finite bound. */
  size_t iterations;            /**< Quasi-Newton iterations taken. */
  int converged;                /**< Nonzero when the gradient tolerance was met. */
} datamunge_stats_MaximumLikelihoodFit;

/** @brief Releases the arrays of @p fit and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_stats_MaximumLikelihoodFit_clear(datamunge_stats_MaximumLikelihoodFit* fit);

/** @brief Maximizes sum_i loglik(theta, i) from @p start (strictly inside the bounds); @p score may be
 *         NULL for central (one-sided near bounds) finite differences.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("maximum_likelihood: need observations,
 *          parameters and a log likelihood", "...: bounds must be empty or have one entry per
 *          parameter", "...: tolerance and step must be positive (step at most 0.1)", "...: parameters
 *          must be finite and inside lower < upper", "...: log likelihood must be finite at the
 *          supplied parameters", "...: log likelihood returned NaN or +infinity", "...: score returned
 *          NaN"); a callback's status; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_maximum_likelihood(
    size_t n, const double* start, size_t p, datamunge_stats_ObservationLogLikelihood log_likelihood,
    datamunge_stats_ObservationScore score, void* user, const datamunge_stats_MaximumLikelihoodOptions* options,
    datamunge_stats_MaximumLikelihoodFit* out);

/** @brief Scores, information and covariances at @p theta (inside the inclusive bounds) without
 *         optimizing.
 *  @return As datamunge_stats_maximum_likelihood(). */
DATAMUNGE_C_API datamunge_status datamunge_stats_evaluate_likelihood(
    size_t n, const double* theta, size_t p, datamunge_stats_ObservationLogLikelihood log_likelihood,
    datamunge_stats_ObservationScore score, void* user, const datamunge_stats_MaximumLikelihoodOptions* options,
    datamunge_stats_MaximumLikelihoodFit* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_MAXIMUM_LIKELIHOOD_H */
