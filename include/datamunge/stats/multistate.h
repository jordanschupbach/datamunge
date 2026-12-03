/** @file multistate.h
 *  @brief Multi-state survival: the Aalen-Johansen estimator with infinitesimal-jackknife standard
 *         errors, competing-risk cumulative incidence and Gray's test.
 *
 *  C++: datamunge/stats/multistate.hpp wraps this API.
 *
 *  Reference: O. O. Aalen and S. Johansen (1978), Scandinavian Journal of Statistics 5, 141-150;
 *  R. J. Gray (1988), A class of K-sample tests for comparing the cumulative incidence of a competing
 *  risk, Annals of Statistics 16(3), 1141-1154.
 */
#ifndef DATAMUNGE_STATS_MULTISTATE_H
#define DATAMUNGE_STATS_MULTISTATE_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief One at-risk interval (start, stop] in state `from`, ending in `to` (= from when censored). */
typedef struct datamunge_stats_MultiStateRecord {
  double start; /**< Entry time. */
  double stop;  /**< Exit time, greater than start. */
  int from;     /**< State during the interval. */
  int to;       /**< State entered at stop. */
  int id;       /**< Subject for clustering (negative: own subject). */
} datamunge_stats_MultiStateRecord;

/** @brief Aalen-Johansen estimate (row-major arrays library-allocated; release with
 *  datamunge_stats_AalenJohansenEstimate_clear()). */
typedef struct datamunge_stats_AalenJohansenEstimate {
  size_t states;           /**< K states. */
  size_t time_count;       /**< T distinct exit times. */
  double* initial;         /**< K initial state probabilities. */
  double* times;           /**< T increasing exit times. */
  double* probabilities;   /**< T x K state occupation probabilities. */
  double* standard_errors; /**< T x K infinitesimal-jackknife standard errors. */
  double* at_risk;         /**< T x K numbers at risk just before each time. */
  double* increments;      /**< T blocks of K x K intensity increments. */
} datamunge_stats_AalenJohansenEstimate;

/** @brief Releases @p e and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_stats_AalenJohansenEstimate_clear(datamunge_stats_AalenJohansenEstimate* e);

/** @brief Aalen-Johansen estimate from @p n records; @p states = 0 uses the largest state + 1.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("aalen_johansen: no records", "aalen_johansen:
 *          intervals need finite start < stop", "aalen_johansen: states must be nonnegative",
 *          "aalen_johansen: a state exceeds the state count"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_aalen_johansen(const datamunge_stats_MultiStateRecord* records,
                                                               size_t n, size_t states,
                                                               datamunge_stats_AalenJohansenEstimate* out);

/** @brief Competing-risk observation: time and cause (0 = censored). */
typedef struct datamunge_stats_CompetingRiskObservation {
  double time; /**< Follow-up time. */
  int cause;   /**< 0 for censoring, otherwise the cause. */
} datamunge_stats_CompetingRiskObservation;

/** @brief Cumulative incidence of each cause (state 0 = event free) by Aalen-Johansen.
 *  @return As datamunge_stats_aalen_johansen(), plus DATAMUNGE_INVALID_ARGUMENT ("cumulative_incidence: no
 *          observations", "cumulative_incidence: need positive finite times and causes >= 0"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_cumulative_incidence(
    const datamunge_stats_CompetingRiskObservation* observations, size_t n, datamunge_stats_AalenJohansenEstimate* out);

/** @brief State probabilities at @p time: @p initial until the first time, then the last row at or
 *         before @p time (K values into @p out). */
DATAMUNGE_C_API void datamunge_stats_aalen_johansen_state_probabilities(size_t states, const double* initial,
                                                                       const double* times, size_t time_count,
                                                                       const double* probabilities, double time,
                                                                       double* out);

/** @brief Transition matrix P(s, t) as the product integral of the increments over (s, t] (K x K into @p out).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("AalenJohansenEstimate::transition_matrix: need
 *          s <= t"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_aalen_johansen_transition_matrix(size_t states, const double* times,
                                                                                 size_t time_count,
                                                                                 const double* increments, double s,
                                                                                 double t, double* out);

/** @brief Gray's tests, one per cause (library-allocated; release with datamunge_stats_GrayTests_clear()). */
typedef struct datamunge_stats_GrayTests {
  size_t count;               /**< Number of causes tested. */
  size_t df;                  /**< Groups minus one (score length). */
  int* causes;                /**< count causes in increasing order. */
  double* scores;             /**< count x df scores. */
  double* variances;          /**< count blocks of df x df covariances. */
  double* statistics;         /**< count statistics. */
  double* p_values;           /**< count upper chi-square p-values. */
} datamunge_stats_GrayTests;

/** @brief Releases @p t and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_stats_GrayTests_clear(datamunge_stats_GrayTests* t);

/** @brief Gray's K-sample tests of equal cumulative incidence across @p groups (optionally stratified;
 *         @p strata NULL with strata_size 0 means one stratum).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("gray_test: need one group (and stratum) per
 *          observation", "gray_test: rho must be finite and nonnegative", "gray_test: need at least two
 *          groups", "gray_test: invalid time or cause", "gray_test: no failures"); DATAMUNGE_RUNTIME_ERROR
 *          ("gray_test: score variance is singular"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_gray_test(const datamunge_stats_CompetingRiskObservation* observations,
                                                          size_t n, const int* groups, size_t groups_size, double rho,
                                                          const int* strata, size_t strata_size,
                                                          datamunge_stats_GrayTests* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_MULTISTATE_H */
