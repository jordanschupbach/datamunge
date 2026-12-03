/** @file tail_index.h
 *  @brief Tail-index (extreme value index) estimation from upper order statistics: Hill,
 *         Pickands and the Dekkers-Einmahl-de Haan moment estimators, paths over the number k
 *         of order statistics, and Weissman extrapolated quantiles.
 *
 *  C++: datamunge/stats/tail_index.hpp wraps this API.
 *
 *  References: Hill (1975); Pickands (1975); Dekkers, Einmahl and de Haan (1989);
 *  Weissman (1978).
 */
#ifndef DATAMUNGE_STATS_TAIL_INDEX_H
#define DATAMUNGE_STATS_TAIL_INDEX_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Tail-index estimator. */
typedef enum datamunge_stats_TailIndexMethod {
  DATAMUNGE_STATS_TAIL_INDEX_HILL = 0,     /**< Hill: mean log excess over X_{n-k:n}; xi > 0, positive data. */
  DATAMUNGE_STATS_TAIL_INDEX_PICKANDS = 1, /**< Pickands: any xi, location-scale invariant (4k <= n). */
  DATAMUNGE_STATS_TAIL_INDEX_MOMENT = 2    /**< Dekkers-Einmahl-de Haan moment estimator; k >= 2, positive data. */
} datamunge_stats_TailIndexMethod;

/** @brief A tail-index estimate at one k. */
typedef struct datamunge_stats_TailIndexEstimate {
  size_t k;              /**< Number of upper order statistics used. */
  double threshold;      /**< The order statistic X_{n-k:n} the estimate conditions on. */
  double estimate;       /**< Estimated extreme value index xi. */
  double standard_error; /**< Asymptotic standard error at the estimate (ignores bias). */
  double lower;          /**< Lower end of the normal interval. */
  double upper;          /**< Upper end of the normal interval. */
} datamunge_stats_TailIndexEstimate;

/** @brief Estimates the extreme value index from the k largest of @p n observations.
 *  @param data Finite observations.  @param n Number of observations.
 *  @param k 1 <= k < n (Pickands: 4k <= n; moment: k >= 2).
 *  @param method Estimator.  @param confidence Interval level in (0, 1) (C++ default 0.95).
 *  @param out Receives the estimate.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("tail_index: ...": nonfinite data,
 *          confidence, k out of range, nonpositive threshold for Hill/moment) or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_tail_index(const double* data, size_t n, size_t k,
                                                            datamunge_stats_TailIndexMethod method, double confidence,
                                                            datamunge_stats_TailIndexEstimate* out);

/** @brief Estimates for every k in [k_min, min(k_max, admissible maximum)], stopping at the first
 *         nonpositive threshold for Hill/moment.
 *  @param out Receives the estimates (datamunge_alloc; NULL when empty), released with datamunge_free().
 *  @param count Receives the number of estimates.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT (nonfinite data, confidence,
 *          "tail_index_path: need lowest admissible k <= k_min <= k_max") or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_tail_index_path(const double* data, size_t n,
                                                                 datamunge_stats_TailIndexMethod method, size_t k_min,
                                                                 size_t k_max, double confidence,
                                                                 datamunge_stats_TailIndexEstimate** out,
                                                                 size_t* count);

/** @brief Weissman extrapolated quantile X_{n-k:n} ((k+1)/((n+1)p))^xi with the Hill estimate at k.
 *  @param p Exceedance probability in (0, 1).  @param out Receives the quantile.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("weissman_quantile: p must be in (0, 1)",
 *          or as datamunge_stats_tail_index()) or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_weissman_quantile(const double* data, size_t n, size_t k, double p,
                                                                   double* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_TAIL_INDEX_H */
