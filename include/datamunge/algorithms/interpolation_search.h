/** @file interpolation_search.h
 *  @brief Exact-floor interpolation search on nondecreasing int arrays, with work counts and probes.
 *
 *  Each step guards key against the endpoint values, takes the equal-endpoint shortcut when
 *  they are equal, and otherwise inspects lo + floor((key - a[lo]) (hi - lo) / (a[hi] - a[lo]))
 *  computed in exact 128-bit arithmetic. Sortedness is not checked.
 *
 *  C++: datamunge/algorithms/interpolation_search.hpp wraps this API.
 */
#ifndef DATAMUNGE_ALGORITHMS_INTERPOLATION_SEARCH_H
#define DATAMUNGE_ALGORITHMS_INTERPOLATION_SEARCH_H

#include <datamunge/algorithms/search_result.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Input and history limits (zero disables either). */
typedef struct datamunge_algorithms_InterpolationSearchOptions {
  size_t max_elements; /**< Complete input element count; zero disables. */
  size_t max_probes;   /**< Recorded probe count (trace only); zero disables. */
} datamunge_algorithms_InterpolationSearchOptions;

/** @brief Logical tests executed. */
typedef struct datamunge_algorithms_InterpolationSearchWork {
  size_t endpoint_guards; /**< Low-end/high-end key range tests. */
  size_t flat_tests;      /**< low_value == high_value tests. */
  size_t key_comparisons; /**< candidate == key and candidate < key tests. */
} datamunge_algorithms_InterpolationSearchWork;

/** @brief One candidate inspection. */
typedef struct datamunge_algorithms_InterpolationSearchProbe {
  ptrdiff_t lo;         /**< Inclusive low bound before the probe. */
  ptrdiff_t hi;         /**< Inclusive high bound before the probe. */
  ptrdiff_t position;   /**< Inspected index. */
  int low_value;        /**< Value at lo. */
  int high_value;       /**< Value at hi. */
  int value;            /**< Candidate value. */
  uint64_t numerator;   /**< key - low_value, zero for flat. */
  uint64_t denominator; /**< high_value - low_value, zero for flat. */
  size_t offset;        /**< Floored index offset, zero for flat. */
  bool flat;            /**< Equal-endpoint shortcut taken. */
} datamunge_algorithms_InterpolationSearchProbe;

/** @brief Result and work of one execution. */
typedef struct datamunge_algorithms_InterpolationSearchRun {
  datamunge_algorithms_SearchResult result;         /**< First encountered match. */
  datamunge_algorithms_InterpolationSearchWork work; /**< Logical tests. */
} datamunge_algorithms_InterpolationSearchRun;

/** @brief Run and probes. Release with datamunge_algorithms_InterpolationSearchTrace_free(). */
typedef struct datamunge_algorithms_InterpolationSearchTrace {
  datamunge_algorithms_InterpolationSearchRun run;       /**< Result and work. */
  datamunge_algorithms_InterpolationSearchProbe* probes; /**< Library-allocated probes (NULL when none). */
  size_t probe_count;                                    /**< Number of probes. */
} datamunge_algorithms_InterpolationSearchTrace;

/** @brief Releases @p trace's probes and zeroes it (NULL is allowed).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_InterpolationSearchTrace_free(
    datamunge_algorithms_InterpolationSearchTrace* trace);

/** @brief Searches @p a for @p key.
 *  @param a The nondecreasing array (may be NULL when n is 0).
 *  @param n Its length.
 *  @param key The key.
 *  @param options Limits; max_probes is ignored.
 *  @param out Receives the run.
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR "interpolation complete input size" for a length over
 *          PTRDIFF_MAX or max_elements, or "interpolation count" on counter exhaustion. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_interpolation_search_run(
    const int* a, size_t n, int key, datamunge_algorithms_InterpolationSearchOptions options,
    datamunge_algorithms_InterpolationSearchRun* out);

/** @brief As datamunge_algorithms_interpolation_search_run(), recording every probe.
 *  @param a The nondecreasing array (may be NULL when n is 0).
 *  @param n Its length.
 *  @param key The key.
 *  @param options Limits.
 *  @param out Receives the trace; release with datamunge_algorithms_InterpolationSearchTrace_free().
 *  @return As the run; DATAMUNGE_LENGTH_ERROR "interpolation actual probe cap"; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_interpolation_search_trace(
    const int* a, size_t n, int key, datamunge_algorithms_InterpolationSearchOptions options,
    datamunge_algorithms_InterpolationSearchTrace* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_INTERPOLATION_SEARCH_H */
