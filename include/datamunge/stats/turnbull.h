/** @file turnbull.h
 *  @brief Turnbull's nonparametric maximum likelihood estimator for interval-censored times.
 *
 *  Innermost intervals come from the sorted endpoints; their masses are fitted by
 *  self-consistency (EM) iterations with KKT-guided dropping and reviving of zero masses.
 *
 *  C++: datamunge/stats/turnbull.hpp wraps this API.
 */
#ifndef DATAMUNGE_STATS_TURNBULL_H
#define DATAMUNGE_STATS_TURNBULL_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/stats/aft.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Iteration controls (C++ TurnbullOptions; defaults 1e-10 and 100000). */
typedef struct datamunge_stats_TurnbullOptions {
  double tolerance;      /**< Stop when the largest KKT violation max_j d_j/n - 1 falls below this. */
  size_t max_iterations; /**< Self-consistency iteration limit. */
} datamunge_stats_TurnbullOptions;

/** @brief One innermost interval with its mass (C++ TurnbullInterval). */
typedef struct datamunge_stats_TurnbullInterval {
  double lower;     /**< Left end. */
  double upper;     /**< Right end. */
  int lower_closed; /**< Nonzero for a single exact point [t, t]; otherwise (lower, upper]. */
  double mass;      /**< Estimated probability that the event lies in the interval. */
} datamunge_stats_TurnbullInterval;

/** @brief Fitted Turnbull estimate (C++ TurnbullEstimate); release with datamunge_stats_TurnbullEstimate_clear(). */
typedef struct datamunge_stats_TurnbullEstimate {
  datamunge_stats_TurnbullInterval* intervals; /**< Support intervals, increasing (datamunge_alloc). */
  size_t n_intervals;                          /**< Number of support intervals. */
  size_t candidate_intervals;                  /**< Innermost intervals before dropping zero masses. */
  double log_likelihood;                       /**< sum_i log sum_{j in I_i} p_j. */
  double kkt_violation;                        /**< max_j (d_j / n - 1). */
  size_t iterations;                           /**< Iterations used. */
  int converged;                               /**< Nonzero if the tolerance was met. */
} datamunge_stats_TurnbullEstimate;

/** @brief The C++ default options (tolerance 1e-10, 100000 iterations).
 *  @return The options. */
DATAMUNGE_C_API datamunge_stats_TurnbullOptions datamunge_stats_TurnbullOptions_default(void);

/** @brief Releases the intervals of @p estimate and zeroes it (NULL is allowed).
 *  @param estimate The estimate. */
DATAMUNGE_C_API void datamunge_stats_TurnbullEstimate_clear(datamunge_stats_TurnbullEstimate* estimate);

/** @brief Fits the Turnbull estimator.
 *  @param times Censored times (lower finite and >= 0, upper >= lower, no NaN).
 *  @param n Number of times (at least one).
 *  @param options Iteration controls.
 *  @param out Receives the estimate on success (overwritten without freeing; release with
 *         datamunge_stats_TurnbullEstimate_clear()).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("turnbull: no observations",
 *          "turnbull: invalid censored time"), or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_turnbull(const datamunge_stats_CensoredTime* times, size_t n,
                                                          const datamunge_stats_TurnbullOptions* options,
                                                          datamunge_stats_TurnbullEstimate* out);

/** @brief Survival function S(t) = 1 - (mass of intervals lying at or below t), floored at 0.
 *  @param intervals Support intervals.  @param n Their count.
 *  @param time The time t.
 *  @return S(t). */
DATAMUNGE_C_API double datamunge_stats_turnbull_survival(const datamunge_stats_TurnbullInterval* intervals, size_t n,
                                                         double time);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_TURNBULL_H */
