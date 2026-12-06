/** @file comb_sort.h
 *  @brief In-place integer comb sort and bubble-sort baseline (C++: comb_sort.hpp). */
#ifndef DATAMUNGE_ALGORITHMS_COMB_SORT_H
#define DATAMUNGE_ALGORITHMS_COMB_SORT_H

#include <stdbool.h>
#include <stddef.h>
#include <datamunge/base/status.h>

DATAMUNGE_C_BEGIN

/** @brief Actual aggregate work, including the terminal zero-swap scan. */
typedef struct datamunge_algorithms_ExchangeSortWork {
  size_t key_comparisons; /**< Strict comparisons. */
  size_t swaps;           /**< Exchanges. */
  size_t pass_count;      /**< Complete scans. */
  size_t gap_one_passes;  /**< Complete scans with unit gap. */
} datamunge_algorithms_ExchangeSortWork;

/** @brief Observe one actual comb sort pass, including the terminal scan.
 *  @param userdata Unmodified callback context.
 *  @param gap Gap used for this scan.
 *  @param swaps Strict exchanges performed in this scan.
 *  @param stopped True on the terminal gap-one zero-swap scan.
 *  @param values Current values, valid for the duration of the call.
 *  @param indices Original positions carried by the actual exchanges.
 *  @param count Length of @p values and @p indices. Comparisons for this pass equal count minus gap.
 *  @return DATAMUNGE_OK to continue, or any error to stop. */
typedef datamunge_status (*datamunge_algorithms_CombSortObserver)(
    void* userdata, size_t gap, size_t swaps, bool stopped, const int* values, const size_t* indices, size_t count);

/** @brief Return max(1, floor(10 * gap / 13)) without overflow.
 *  @param gap Previous gap, including zero.
 *  @return Next positive gap. */
DATAMUNGE_C_API size_t datamunge_algorithms_comb_sort_next_gap(size_t gap);

/** @brief Sort signed integers in place with strict gapped exchanges.
 *  @param values Mutable array of @p count values.
 *  @param count Number of values.
 *  @param work Optional aggregate counters, written on success.
 *  @return DATAMUNGE_OK or DATAMUNGE_OVERFLOW when a requested counter cannot fit. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_comb_sort(int* values, size_t count,
                                                             datamunge_algorithms_ExchangeSortWork* work);

/** @brief Sort with a positive pass limit and emit the actual pass states.
 *  @param values Mutable array of @p count values.
 *  @param count Number of values.
 *  @param max_passes Maximum scans, including the terminating scan.
 *  @param indices Caller-owned array of @p count entries initialized to identity by this call.
 *  @param observer Optional observer called after each pass.
 *  @param userdata Context passed to @p observer.
 *  @param work Optional aggregate counters, written on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for a zero limit, DATAMUNGE_LENGTH_ERROR when
 *          another pass would exceed the limit, DATAMUNGE_OVERFLOW, or a callback error.
 *          On a mid-sort failure the arrays retain the state reached so far. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_comb_sort_trace(
    int* values, size_t count, size_t max_passes, size_t* indices, datamunge_algorithms_CombSortObserver observer,
    void* userdata, datamunge_algorithms_ExchangeSortWork* work);

/** @brief Sort using adjacent strict exchanges and optionally count actual work.
 *  @param values Mutable array of @p count values.
 *  @param count Number of values.
 *  @param work Optional aggregate counters, written on success.
 *  @return DATAMUNGE_OK or DATAMUNGE_OVERFLOW when a requested counter cannot fit. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_bubble_sort_work(
    int* values, size_t count, datamunge_algorithms_ExchangeSortWork* work);

DATAMUNGE_C_END
#endif
