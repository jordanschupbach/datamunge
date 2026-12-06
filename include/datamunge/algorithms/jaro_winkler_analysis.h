/** @file jaro_winkler_analysis.h
 *  @brief Jaro–Winkler fixtures, actual accepted match diagrams, and native ranking. */
#ifndef DATAMUNGE_ALGORITHMS_JARO_WINKLER_ANALYSIS_H
#define DATAMUNGE_ALGORITHMS_JARO_WINKLER_ANALYSIS_H

#include <datamunge/algorithms/jaro_winkler.h>
#include <datamunge/plot/diagram.h>

DATAMUNGE_C_BEGIN

/** @brief One borrowed fixture pair. */
typedef struct datamunge_algorithms_JaroWinklerNamePair {
  datamunge_text first;  /**< First source string. */
  datamunge_text second; /**< Second source string. */
} datamunge_algorithms_JaroWinklerNamePair;

/** @brief Borrow the historical ordered fixture pairs.
 *  @param count Receives the number of pairs.
 *  @return Static length-delimited ASCII pairs. */
DATAMUNGE_C_API const datamunge_algorithms_JaroWinklerNamePair*
datamunge_algorithms_jaro_winkler_name_pairs(size_t* count);

/** @brief Read one original inspection from a trace.
 *  @param user Caller context.
 *  @param index Original event index.
 *  @return Actual recorded event. */
typedef datamunge_algorithms_JaroWinklerEvent (
    *datamunge_algorithms_JaroWinklerReadEvent)(const void* user, size_t index);

/** @brief Draw only accepted candidate matches from the supplied original bytes and history.
 *  @param first First original byte string.
 *  @param second Second original byte string.
 *  @param matches Recorded accepted match count.
 *  @param event_count Number of actual inspections.
 *  @param read Returns each recorded event in input order; required when event_count is positive.
 *  @param user Caller context.
 *  @param max_total_bytes Complete display cap; zero disables it.
 *  @param out Receives an owned diagram, released with datamunge_plot_Diagram_free().
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR or a diagram error. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_jaro_winkler_match_diagram(
    datamunge_text                            first,
    datamunge_text                            second,
    size_t                                    matches,
    size_t                                    event_count,
    datamunge_algorithms_JaroWinklerReadEvent read,
    const void*                               user,
    size_t                                    max_total_bytes,
    datamunge_plot_Diagram**                  out);

/** @brief Complete caps for candidate ranking, zero disables either cap. */
typedef struct datamunge_algorithms_JaroWinklerRankLimits {
  size_t max_candidates;  /**< Full number of candidate rows. */
  size_t max_total_bytes; /**< Combined query and candidate byte count. */
} datamunge_algorithms_JaroWinklerRankLimits;

/** @brief One original candidate row index and its actual scoring result. */
typedef struct datamunge_algorithms_JaroWinklerRankedName {
  size_t                              index; /**< Index into the original names array. */
  datamunge_algorithms_JaroWinklerRun score; /**< Actual query-first score and work counters. */
} datamunge_algorithms_JaroWinklerRankedName;

/** @brief Score each admitted candidate and return top-k original indices with their scores.
 *  @param names Borrowed length-delimited candidate names in original order.
 *  @param count Number of candidates.
 *  @param query Borrowed length-delimited query.
 *  @param k Maximum return count; zero only validates inputs.
 *  @param prefix_scale Finite boost factor in [0,.25].
 *  @param limits Complete input limits.
 *  @param out Receives the result array, released with datamunge_free(); NULL when empty.
 *  @param result_count Receives min(k, count).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR or DATAMUNGE_NO_MEMORY.
 */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_jaro_winkler_rank(
    const datamunge_text*                        names,
    size_t                                       count,
    datamunge_text                               query,
    size_t                                       k,
    double                                       prefix_scale,
    datamunge_algorithms_JaroWinklerRankLimits   limits,
    datamunge_algorithms_JaroWinklerRankedName** out,
    size_t*                                      result_count);

DATAMUNGE_C_END
#endif
