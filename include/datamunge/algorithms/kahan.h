/** @file kahan.h
 *  @brief Original-order double Kahan compensated summation with complete arithmetic capture.
 *
 *  C++: datamunge/algorithms/kahan.hpp wraps this API (datamunge::algorithms::KahanAccumulator,
 *  kahan_sum, kahan_trace).
 *
 *  Reference: W. Kahan (1965), Further remarks on reducing truncation errors, CACM 8(1), 40.
 */
#ifndef DATAMUNGE_ALGORITHMS_KAHAN_H
#define DATAMUNGE_ALGORITHMS_KAHAN_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Rounded operations of one compensated update. */
typedef struct datamunge_algorithms_KahanStep {
  size_t index;             /**< Zero-based update index. */
  double value;             /**< Input value. */
  double sum_before;        /**< Prior running sum. */
  double correction_before; /**< Prior compensation. */
  double adjusted;          /**< value - correction_before. */
  double total;             /**< sum_before + adjusted (the new sum). */
  double correction_after;  /**< (total - sum_before) - adjusted. */
} datamunge_algorithms_KahanStep;

/** @brief Running Kahan state (plain value; zero-initialize to start). */
typedef struct datamunge_algorithms_KahanAccumulator {
  double sum;        /**< Running sum. */
  double correction; /**< Running compensation. */
  size_t count;      /**< Completed updates. */
} datamunge_algorithms_KahanAccumulator;

/** @brief Sum and per-element records. Release with datamunge_algorithms_KahanTrace_free(). */
typedef struct datamunge_algorithms_KahanTrace {
  double sum;                            /**< Final running sum (zero for empty input). */
  datamunge_algorithms_KahanStep* steps; /**< Records in input order (library-allocated). */
  size_t step_count;                     /**< Number of records. */
} datamunge_algorithms_KahanTrace;

/** @brief Adds one value.
 *  @param self The accumulator.
 *  @param value The value.
 *  @param step Receives the record (may be NULL).
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("Kahan count overflow") when the count is saturated. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_KahanAccumulator_add(datamunge_algorithms_KahanAccumulator* self,
                                                                           double value,
                                                                           datamunge_algorithms_KahanStep* step);

/** @brief Adds @p value @p n times.
 *  @param self The accumulator.
 *  @param value The value.
 *  @param n Repetitions.
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("Kahan complete repeat count") when the count would overflow. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_KahanAccumulator_add_repeated(
    datamunge_algorithms_KahanAccumulator* self, double value, size_t n);

/** @brief Kahan sum in input order.
 *  @param xs Values.
 *  @param n Number of values.
 *  @return The compensated sum. */
DATAMUNGE_C_API double datamunge_algorithms_kahan_sum(const double* xs, size_t n);

/** @brief Kahan sum with one record per value.
 *  @param xs Values.
 *  @param n Number of values.
 *  @param max_entries Record ceiling; zero disables it.
 *  @param out Receives the trace (zeroed on failure).
 *  @return DATAMUNGE_OK; DATAMUNGE_LENGTH_ERROR ("Kahan complete record ceiling"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_kahan_trace(const double* xs, size_t n, size_t max_entries,
                                                                  datamunge_algorithms_KahanTrace* out);

/** @brief Releases a trace's records and zeroes it (NULL is ignored).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_KahanTrace_free(datamunge_algorithms_KahanTrace* trace);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_KAHAN_H */
