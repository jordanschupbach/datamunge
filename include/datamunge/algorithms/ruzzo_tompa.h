/** @file ruzzo_tompa.h
 *  @brief Ruzzo-Tompa all maximal scoring subsequences with widened prefixes and histories.
 *
 *  C++: datamunge/algorithms/ruzzo_tompa.hpp wraps this API.
 *
 *  Reference: Ruzzo and Tompa (1999), A linear time algorithm for finding all maximal scoring
 *  subsequences. This implementation scans predecessors directly (quadratic worst case).
 */
#ifndef DATAMUNGE_ALGORITHMS_RUZZO_TOMPA_H
#define DATAMUNGE_ALGORITHMS_RUZZO_TOMPA_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief One positive segment [begin, end) and its score. */
typedef struct datamunge_algorithms_ScoringSegment {
  size_t begin; /**< First input index, inclusive. */
  size_t end;   /**< First index after the segment. */
  double score; /**< Positive finite prefix-score difference. */
} datamunge_algorithms_ScoringSegment;

/** @brief Size and work policies; zero disables a cap. */
typedef struct datamunge_algorithms_RuzzoOptions {
  size_t max_values;        /**< Score count (default 1000000). */
  size_t max_comparisons;   /**< Prefix comparisons (default 10000000). */
  size_t max_trace_entries; /**< List scalars plus one header per event (default 1000000). */
} datamunge_algorithms_RuzzoOptions;

/** @brief One input event; its candidate list is candidates[candidates_offset ..
 *  candidates_offset + candidates_size) of the run's step_candidates array. */
typedef struct datamunge_algorithms_RuzzoStep {
  size_t input_index;        /**< Processed input position. */
  long double prefix_before; /**< Widened prefix before the value. */
  long double prefix_after;  /**< Widened prefix after the value. */
  bool seeded;               /**< Whether a positive value created a candidate. */
  size_t comparisons;        /**< Comparisons during this event. */
  size_t absorbed;           /**< List entries removed during this event. */
  size_t candidates_offset;  /**< First candidate in step_candidates. */
  size_t candidates_size;    /**< Post-event list length. */
} datamunge_algorithms_RuzzoStep;

/** @brief Segments, work counters and optional history. Release with datamunge_algorithms_RuzzoRun_free(). */
typedef struct datamunge_algorithms_RuzzoRun {
  datamunge_algorithms_ScoringSegment* segments;        /**< Final left-to-right segments. */
  size_t segments_size;                                 /**< Number of segments. */
  size_t values;                                        /**< Values visited. */
  size_t positive_seeds;                                /**< Positive singletons created. */
  size_t comparisons;                                   /**< Prefix comparisons. */
  size_t absorbed;                                      /**< Entries removed during merges. */
  size_t peak_candidates;                               /**< Largest post-event list length. */
  datamunge_algorithms_RuzzoStep* steps;                /**< Events (trace only), else NULL. */
  size_t steps_size;                                    /**< Number of events. */
  datamunge_algorithms_ScoringSegment* step_candidates; /**< Concatenated per-event lists. */
  size_t step_candidates_size;                          /**< Total candidates. */
} datamunge_algorithms_RuzzoRun;

/** @brief Default options.
 *  @return The defaults. */
DATAMUNGE_C_INLINE datamunge_algorithms_RuzzoOptions datamunge_algorithms_RuzzoOptions_default(void) {
  datamunge_algorithms_RuzzoOptions o;
  o.max_values = 1000000;
  o.max_comparisons = 10000000;
  o.max_trace_entries = 1000000;
  return o;
}

/** @brief Finds all maximal scoring segments.
 *  @param scores Finite scores.
 *  @param size Number of scores.
 *  @param options Policies.
 *  @param capture Nonzero to record each event's list.
 *  @param out Receives the run; release with datamunge_algorithms_RuzzoRun_free().
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("Ruzzo: nonfinite source"); DATAMUNGE_LENGTH_ERROR
 *          (source, comparison or history policy); DATAMUNGE_OVERFLOW ("Ruzzo: prefix range",
 *          "Ruzzo: represented segment score"); DATAMUNGE_UNDERFLOW_ERROR ("Ruzzo: unresolved prefix
 *          increment"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_ruzzo_tompa_run(const double* scores, size_t size,
                                                                      datamunge_algorithms_RuzzoOptions options, int capture,
                                                                      datamunge_algorithms_RuzzoRun* out);

/** @brief Releases a run's arrays (NULL is accepted).
 *  @param run The run. */
DATAMUNGE_C_API void datamunge_algorithms_RuzzoRun_free(datamunge_algorithms_RuzzoRun* run);

/** @brief Fixture 1, -1, 1, ..., 1 with positive_count ones (2*positive_count-1 values).
 *  @param positive_count At most 500000.
 *  @param out Caller buffer of 2*positive_count-1 values (unused when zero).
 *  @return DATAMUNGE_OK, or DATAMUNGE_LENGTH_ERROR ("Ruzzo: fixture policy"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_ruzzo_alternating_scores(size_t positive_count, double* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_RUZZO_TOMPA_H */
