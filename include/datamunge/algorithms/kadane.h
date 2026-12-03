/** @file kadane.h
 *  @brief Checked exact-integer maximum-subarray decisions and actual recurrence records.
 *
 *  C++: datamunge/algorithms/kadane.hpp wraps this API (datamunge::algorithms::kadane,
 *  kadane_trace).
 *
 *  Reference: Bentley (1984), Programming Pearls: Algorithm Design Techniques.
 */
#ifndef DATAMUNGE_ALGORITHMS_KADANE_H
#define DATAMUNGE_ALGORITHMS_KADANE_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Best nonempty subarray: sum rounded once to double, half-open original indices. */
typedef struct datamunge_algorithms_MaxSubarray {
  double sum;   /**< Rounded best exact-integer sum; zero for empty input. */
  size_t begin; /**< Inclusive best beginning. */
  size_t end;   /**< Exclusive best end. */
} datamunge_algorithms_MaxSubarray;

/** @brief Recurrence branch taken at one element. */
typedef enum datamunge_algorithms_KadaneAction {
  DATAMUNGE_ALGORITHMS_KADANE_SEED = 0,    /**< Initial first-element state. */
  DATAMUNGE_ALGORITHMS_KADANE_RESTART = 1, /**< Previous running sum negative; prefix discarded. */
  DATAMUNGE_ALGORITHMS_KADANE_EXTEND = 2   /**< Previous running sum nonnegative; value appended. */
} datamunge_algorithms_KadaneAction;

/** @brief Local/global recurrence state after one input element. */
typedef struct datamunge_algorithms_KadaneStep {
  size_t index;                             /**< Original index. */
  int value;                                /**< Inspected value. */
  datamunge_algorithms_KadaneAction action; /**< Producing branch. */
  int64_t running_before;                   /**< Previous running sum (zero on seed). */
  int64_t running_after;                    /**< Exact ending-at-current sum. */
  size_t running_begin;                     /**< Current running subarray beginning. */
  int64_t best_after;                       /**< Exact best sum after this element. */
  size_t best_begin;                        /**< Best range beginning. */
  size_t best_end;                          /**< Best range exclusive end. */
  bool best_changed;                        /**< Strict improvement (true on seed). */
} datamunge_algorithms_KadaneStep;

/** @brief Answer plus one record per element. Release with datamunge_algorithms_KadaneTrace_free(). */
typedef struct datamunge_algorithms_KadaneTrace {
  datamunge_algorithms_MaxSubarray result; /**< Selected range and sum. */
  datamunge_algorithms_KadaneStep* steps;  /**< Records in input order (library-allocated). */
  size_t step_count;                       /**< Number of records. */
} datamunge_algorithms_KadaneTrace;

/** @brief Maximum-sum nonempty contiguous subarray (empty input gives sum 0, range [0,0)).
 *  @param a Values.
 *  @param n Number of values.
 *  @param out Receives the result.
 *  @return DATAMUNGE_OK; DATAMUNGE_OVERFLOW ("Kadane exact running sum") when a running sum exceeds int64. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_kadane(const int* a, size_t n,
                                                             datamunge_algorithms_MaxSubarray* out);

/** @brief Kadane with one state record per element.
 *  @param a Values.
 *  @param n Number of values.
 *  @param max_entries Record ceiling; zero disables it.
 *  @param out Receives the trace (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("Kadane complete record ceiling"); DATAMUNGE_OVERFLOW;
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_kadane_trace(const int* a, size_t n, size_t max_entries,
                                                                   datamunge_algorithms_KadaneTrace* out);

/** @brief Releases a trace's records and zeroes it (NULL is ignored).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_KadaneTrace_free(datamunge_algorithms_KadaneTrace* trace);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_KADANE_H */
