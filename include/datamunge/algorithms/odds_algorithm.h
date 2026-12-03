/** @file odds_algorithm.h
 *  @brief Bruss's odds algorithm for optimal stopping on the last success: sum the odds
 *         p/(1-p) backwards until the sum reaches one (or an event is certain) and stop on the
 *         first success from that index, with long-double suffix probabilities and histories.
 *
 *  C++: datamunge/algorithms/odds_algorithm.hpp wraps this API (odds_algorithm, odds_algorithm_run,
 *  odds_algorithm_trace, odds_threshold_curve, odds_algorithm_demo_probabilities,
 *  odds_secretary_probabilities).
 *
 *  Reference: Bruss (2000), Sum the odds to one and stop, Annals of Probability 28(3).
 */
#ifndef DATAMUNGE_ALGORITHMS_ODDS_ALGORITHM_H
#define DATAMUNGE_ALGORITHMS_ODDS_ALGORITHM_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Threshold and win probability. */
typedef struct datamunge_algorithms_OddsResult {
  size_t threshold;       /**< One-based first eligible event (0 for empty input). */
  double win_probability; /**< Probability of stopping on the last success. */
} datamunge_algorithms_OddsResult;

/** @brief Result with suffix state. */
typedef struct datamunge_algorithms_OddsRun {
  datamunge_algorithms_OddsResult result; /**< Result. */
  size_t visits;                          /**< Events inspected backwards. */
  long double odds_sum;                   /**< Suffix odds sum (certain events excluded). */
  long double no_success;                 /**< Suffix failure product. */
  long double exactly_one;                /**< Suffix exactly-one probability. */
  bool certain;                           /**< The stopping event had p = 1. */
} datamunge_algorithms_OddsRun;

/** @brief One backwards visit. */
typedef struct datamunge_algorithms_OddsStep {
  size_t event;            /**< One-based event index. */
  double probability;      /**< p. */
  long double failure;     /**< 1 - p. */
  long double odds;        /**< p/(1-p), 0 for a certain event. */
  long double sum_before;  /**< Odds sum before. */
  long double sum_after;   /**< Odds sum after. */
  long double none_before; /**< No-success probability before. */
  long double none_after;  /**< No-success probability after. */
  long double one_before;  /**< Exactly-one probability before. */
  long double one_after;   /**< Exactly-one probability after. */
  bool certain;            /**< p == 1. */
  bool reached;            /**< Stop decision. */
} datamunge_algorithms_OddsStep;

/** @brief Visits. Release with datamunge_algorithms_OddsTrace_free(). */
typedef struct datamunge_algorithms_OddsTrace {
  datamunge_algorithms_OddsRun run;     /**< Result. */
  datamunge_algorithms_OddsStep* steps; /**< run.visits steps, reverse event order. */
  size_t captured_entries;              /**< n + 2 + visits. */
} datamunge_algorithms_OddsTrace;

/** @brief One fixed-threshold row. */
typedef struct datamunge_algorithms_OddsThresholdPoint {
  size_t threshold;              /**< One-based threshold (n + 1 = never accept). */
  double win_probability;        /**< Exactly-one suffix probability. */
  double no_success_probability; /**< No-success suffix probability. */
} datamunge_algorithms_OddsThresholdPoint;

/** @brief Runs the algorithm.
 *  @param p Probabilities.  @param n Count.  @param out Receives the run.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("odds: finite probabilities in[0,1] required"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_odds_algorithm_run(const double* p, size_t n,
                                                                         datamunge_algorithms_OddsRun* out);

/** @brief Runs the algorithm with every visit.
 *  @param p Probabilities.  @param n Count.  @param max_entries History cap; zero disables it.
 *  @param out Receives the trace (zeroed on failure).
 *  @return As run(), plus DATAMUNGE_LENGTH_ERROR ("odds: input geometry", "odds: capture base", "odds: capture
 *          quota") and DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_odds_algorithm_trace(const double* p, size_t n,
                                                                           size_t max_entries,
                                                                           datamunge_algorithms_OddsTrace* out);

/** @brief Releases a trace and zeroes it (NULL is ignored).  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_OddsTrace_free(datamunge_algorithms_OddsTrace* trace);

/** @brief Win and no-success probabilities for every threshold 1..n+1.
 *  @param p Probabilities.  @param n Count.  @param max_points Cap on n + 1; zero disables it.
 *  @param rows Buffer of n + 1 rows, or NULL to validate only.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT (as run()); DATAMUNGE_LENGTH_ERROR ("odds: complete curve
 *          geometry"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_odds_threshold_curve(
    const double* p, size_t n, size_t max_points, datamunge_algorithms_OddsThresholdPoint* rows);

/** @brief The ten demonstration probabilities.  @param p Buffer of 10 values. */
DATAMUNGE_C_API void datamunge_algorithms_odds_algorithm_demo_probabilities(double p[10]);

/** @brief The secretary-problem probabilities 1/i.
 *  @param n Count.  @param max_values Cap on n; zero disables it.  @param p Buffer of n values, or NULL to
 *  validate only.
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("odds: complete secretary output geometry"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_odds_secretary_probabilities(size_t n, size_t max_values,
                                                                                   double* p);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_ODDS_ALGORITHM_H */
