/** @file radix_sort.h
 *  @brief Stable signed 64-bit byte-LSD radix sort with origins, counters and optional per-pass
 *         histograms.
 *
 *  C++: datamunge/algorithms/radix_sort.hpp wraps this API (datamunge::algorithms::radix_sort_run,
 *  radix_sort_trace, radix_sort).
 */
#ifndef DATAMUNGE_ALGORITHMS_RADIX_SORT_H
#define DATAMUNGE_ALGORITHMS_RADIX_SORT_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Caps (C++ defaults 1000000 and 1000000; zero disables a cap). */
typedef struct datamunge_algorithms_RadixSortOptions {
  size_t max_keys;          /**< Maximum admitted keys. */
  size_t max_trace_entries; /**< 2n + 514 per recorded pass. */
} datamunge_algorithms_RadixSortOptions;

/** @brief One stable byte pass over sign-biased keys. Its output keys and origins are
 *         result->pass_values / pass_origins [k * size .. (k + 1) * size) for pass k. */
typedef struct datamunge_algorithms_RadixSortPass {
  unsigned shift;       /**< Bit shift 0, 8, ..., 56. */
  size_t counts[256];   /**< Digit histogram. */
  size_t offsets[257];  /**< Prefix starts plus final n. */
} datamunge_algorithms_RadixSortPass;

/** @brief Sorted keys, origins, counters and optional passes. Release with
 *         datamunge_algorithms_RadixSortResult_free(). */
typedef struct datamunge_algorithms_RadixSortResult {
  int64_t* values;                            /**< Ascending keys (size entries). */
  size_t* origins;                            /**< Stable original positions. */
  size_t size;                                /**< Number of keys. */
  datamunge_algorithms_RadixSortPass* passes; /**< Pass records (trace only). */
  size_t pass_count;                          /**< Number of passes recorded. */
  int64_t* pass_values;                       /**< Decoded pass outputs, pass-major. */
  size_t* pass_origins;                       /**< Pass origins, pass-major. */
  size_t digit_reads;                         /**< Counting and scattering digit reads. */
  size_t scatters;                            /**< Key/origin scatter pairs. */
  size_t prefix_steps;                        /**< Histogram-prefix updates. */
} datamunge_algorithms_RadixSortResult;

/** @brief Stably sorts a copy of @p data.
 *  @param data Keys (unchanged).
 *  @param n Number of keys.
 *  @param options Caps.
 *  @param capture Whether to record passes.
 *  @param out Receives the result (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("radix_sort: input/work capacity", "radix_sort:
 *          history capacity", "radix_sort: history policy"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_radix_sort_run(const int64_t* data, size_t n,
                                                                     const datamunge_algorithms_RadixSortOptions* options,
                                                                     bool capture,
                                                                     datamunge_algorithms_RadixSortResult* out);

/** @brief Sorts @p data ascending in place, without caps.
 *  @param data Keys.
 *  @param n Number of keys.
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_radix_sort(int64_t* data, size_t n);

/** @brief Releases a result and zeroes it (NULL is ignored).
 *  @param result The result. */
DATAMUNGE_C_API void datamunge_algorithms_RadixSortResult_free(datamunge_algorithms_RadixSortResult* result);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_RADIX_SORT_H */
