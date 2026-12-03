/** @file profile_likelihood.h
 *  @brief Likelihood-ratio confidence intervals for one parameter from its profile log likelihood:
 *         outward doubling search then bisection on the chi-square(1) contour.
 *
 *  C++: datamunge/stats/profile_likelihood.hpp wraps this API.
 */
#ifndef DATAMUNGE_STATS_PROFILE_LIKELIHOOD_H
#define DATAMUNGE_STATS_PROFILE_LIKELIHOOD_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Evidence for a returned endpoint. */
typedef enum datamunge_stats_ProfileEndpointStatus {
  DATAMUNGE_STATS_PROFILE_ENDPOINT_CROSSING = 0,        /**< The contour was located within tolerance. */
  DATAMUNGE_STATS_PROFILE_ENDPOINT_PARAMETER_BOUND = 1, /**< The finite bound stayed inside the set. */
  DATAMUNGE_STATS_PROFILE_ENDPOINT_SEARCH_LIMIT = 2     /**< The crossing could not be resolved. */
} datamunge_stats_ProfileEndpointStatus;

/** @brief Profile log likelihood at @p x into @p out; a non-OK status aborts and is returned. */
typedef datamunge_status (*datamunge_stats_ProfileFn)(void* user, double x, double* out);

/** @brief Search controls (C++ defaults: 0.95, -Inf, +Inf, step 1, tolerance 1e-8, 64 expansions,
 *  128 bisections). */
typedef struct datamunge_stats_ProfileLikelihoodOptions {
  double confidence_level; /**< Coverage of the asymptotic chi-square cutoff. */
  double lower_bound;      /**< Inclusive parameter lower bound. */
  double upper_bound;      /**< Inclusive parameter upper bound. */
  double initial_step;     /**< Positive first outward step. */
  double tolerance;        /**< Relative bracket width. */
  size_t max_expansions;   /**< Outward evaluations per side. */
  size_t max_bisections;   /**< Bracket refinements per side. */
} datamunge_stats_ProfileLikelihoodOptions;

/** @brief One endpoint. */
typedef struct datamunge_stats_ProfileLikelihoodEndpoint {
  double value;                                 /**< Endpoint in parameter units. */
  datamunge_stats_ProfileEndpointStatus status; /**< Termination status. */
} datamunge_stats_ProfileLikelihoodEndpoint;

/** @brief Interval and cutoff. */
typedef struct datamunge_stats_ProfileLikelihoodInterval {
  datamunge_stats_ProfileLikelihoodEndpoint lower; /**< Lower endpoint. */
  datamunge_stats_ProfileLikelihoodEndpoint upper; /**< Upper endpoint. */
  double likelihood_ratio_cutoff;                  /**< chi-square(1) quantile at the confidence level. */
} datamunge_stats_ProfileLikelihoodInterval;

/** @brief Interval {theta : 2 (l(estimate) - l(theta)) <= cutoff} around the maximizer @p estimate.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("profile_likelihood_interval: invalid estimate
 *          or search controls", also for a NULL @p profile); DATAMUNGE_DOMAIN_ERROR
 *          ("profile_likelihood_interval: log likelihood at estimate must be finite", "...: invalid
 *          profile log likelihood", "...: profile exceeds likelihood at estimate"); the callback's
 *          status. */
DATAMUNGE_C_API datamunge_status datamunge_stats_profile_likelihood_interval(
    double estimate, datamunge_stats_ProfileFn profile, void* user,
    const datamunge_stats_ProfileLikelihoodOptions* options, datamunge_stats_ProfileLikelihoodInterval* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_PROFILE_LIKELIHOOD_H */
