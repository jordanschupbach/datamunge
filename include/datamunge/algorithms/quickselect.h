/** @file quickselect.h
 *  @brief Duplicate-safe three-way quickselect (median-of-three or median-of-medians pivots)
 *         with partition histories and selected-work counters.
 *
 *  C++: datamunge/algorithms/quickselect.hpp wraps this API (datamunge::algorithms::
 *  quickselect_run, quickselect_trace, quickselect, quickselect_mom, quickselect_scaling).
 *
 *  References: Hoare (1961), Algorithm 65: Find; Blum, Floyd, Pratt, Rivest and Tarjan (1973),
 *  Time bounds for selection.
 */
#ifndef DATAMUNGE_ALGORITHMS_QUICKSELECT_H
#define DATAMUNGE_ALGORITHMS_QUICKSELECT_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Pivot rule and caps (C++ defaults: false, 10000000, 1000000; zero disables a cap). */
typedef struct datamunge_algorithms_QuickselectOptions {
  bool median_of_medians;   /**< BFPRT pivots instead of median-of-three. */
  size_t max_operations;    /**< Comparisons, swaps and insertion writes combined. */
  size_t max_trace_entries; /**< Range length plus one per record. */
} datamunge_algorithms_QuickselectOptions;

/** @brief One three-way partition; its range after partitioning is
 *         result->step_values[values_offset .. values_offset + hi - lo). */
typedef struct datamunge_algorithms_QuickselectStep {
  size_t lo;            /**< Inclusive range start. */
  size_t hi;            /**< Exclusive range end. */
  size_t rank;          /**< Target rank of this selection call. */
  size_t equal_begin;   /**< First index equal to the pivot. */
  size_t equal_end;     /**< First index greater than the pivot. */
  size_t depth;         /**< BFPRT nesting depth (0 for the outer selection). */
  int64_t pivot;        /**< The pivot. */
  size_t values_offset; /**< Start of the range copy in step_values. */
} datamunge_algorithms_QuickselectStep;

/** @brief Answer, rearranged keys, work and optional steps. Release with
 *         datamunge_algorithms_QuickselectResult_free(). */
typedef struct datamunge_algorithms_QuickselectResult {
  int64_t value;                               /**< Key at the requested rank. */
  int64_t* values;                             /**< Final rearranged keys (size entries). */
  size_t size;                                 /**< Number of keys. */
  datamunge_algorithms_QuickselectStep* steps; /**< Partitions (trace only). */
  size_t step_count;                           /**< Number of partitions recorded. */
  int64_t* step_values;                        /**< Range copies. */
  size_t comparisons;                          /**< Key comparisons. */
  size_t swaps;                                /**< Swap calls, including self-swaps. */
  size_t writes;                               /**< Insertion-sort assignments. */
  size_t operations;                           /**< comparisons + swaps + writes. */
  size_t partitions;                           /**< Partitions, including BFPRT subsearches. */
} datamunge_algorithms_QuickselectResult;

/** @brief Comparison totals of both pivot rules for one input size. */
typedef struct datamunge_algorithms_QuickselectScaling {
  size_t size;              /**< Keys per trial. */
  size_t trials;            /**< Arrays per size. */
  size_t comparisons;       /**< Median-of-three comparisons over all trials. */
  size_t bfprt_comparisons; /**< BFPRT comparisons over the same arrays. */
} datamunge_algorithms_QuickselectScaling;

/** @brief Selects the k-th smallest of a copy of @p data.
 *  @param data Keys.
 *  @param n Number of keys.
 *  @param k Zero-based rank.
 *  @param options Pivot rule and caps (history cap unused).
 *  @param out Receives the result (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("quickselect: empty input or invalid rank");
 *          DATAMUNGE_LENGTH_ERROR ("quickselect: work policy"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_quickselect_run(
    const int64_t* data, size_t n, size_t k, const datamunge_algorithms_QuickselectOptions* options,
    datamunge_algorithms_QuickselectResult* out);

/** @brief As datamunge_algorithms_quickselect_run(), recording every partition.
 *  @param data Keys.
 *  @param n Number of keys.
 *  @param k Zero-based rank.
 *  @param options Pivot rule and caps.
 *  @param out Receives the result (zeroed on failure).
 *  @return As quickselect_run, plus DATAMUNGE_LENGTH_ERROR ("quickselect: history policy"). */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_quickselect_trace(
    const int64_t* data, size_t n, size_t k, const datamunge_algorithms_QuickselectOptions* options,
    datamunge_algorithms_QuickselectResult* out);

/** @brief k-th smallest key by median-of-three quickselect, without caps.
 *  @param data Keys (unchanged).
 *  @param n Number of keys.
 *  @param k Zero-based rank.
 *  @param out Receives the key.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_quickselect(const int64_t* data, size_t n, size_t k,
                                                                  int64_t* out);

/** @brief k-th smallest key by median-of-medians (BFPRT) selection, without caps.
 *  @param data Keys (unchanged).
 *  @param n Number of keys.
 *  @param k Zero-based rank.
 *  @param out Receives the key.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_quickselect_mom(const int64_t* data, size_t n, size_t k,
                                                                      int64_t* out);

/** @brief Comparison counts of both pivot rules on seeded uniform keys in [0, 1000000]
 *         (MT19937-64 words through datamunge_random_uniform_u64), rank n/2, default caps.
 *  @param sizes Positive sizes, in generation order.
 *  @param count Number of sizes.
 *  @param trials Positive arrays per size.
 *  @param seed MT19937-64 seed (C++ default 20240727).
 *  @param max_keys Cap on all generated keys (C++ default 1000000); zero disables it.
 *  @param out Caller buffer of @p count rows.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("quickselect_scaling: zero trials",
 *          "quickselect_scaling: zero size"); DATAMUNGE_LENGTH_ERROR ("quickselect_scaling: key
 *          capacity", "quickselect_scaling: key policy", "quickselect_scaling: comparison capacity",
 *          "quickselect: work policy"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_quickselect_scaling(
    const size_t* sizes, size_t count, size_t trials, uint64_t seed, size_t max_keys,
    datamunge_algorithms_QuickselectScaling* out);

/** @brief Releases a result and zeroes it (NULL is ignored).
 *  @param result The result. */
DATAMUNGE_C_API void datamunge_algorithms_QuickselectResult_free(datamunge_algorithms_QuickselectResult* result);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_QUICKSELECT_H */
