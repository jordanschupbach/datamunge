/** @file exchange_sorts.h
 *  @brief Greedy prefix-reversal sorting (C++: exchange_sorts.hpp). */
#ifndef DATAMUNGE_ALGORITHMS_EXCHANGE_SORTS_H
#define DATAMUNGE_ALGORITHMS_EXCHANGE_SORTS_H

#include <stddef.h>
#include <datamunge/base/status.h>

DATAMUNGE_C_BEGIN

/** @brief Observe an actual prefix reversal.
 *  @param userdata Caller-supplied context.
 *  @param prefix Length of the reversed prefix.
 *  @param values Array after the reversal, valid for the duration of the call.
 *  @param count Number of values.
 *  @return DATAMUNGE_OK to continue or any error to stop. */
typedef datamunge_status (*datamunge_algorithms_PancakeFlipObserver)(
    void* userdata, size_t prefix, const int* values, size_t count);

/** @brief Observe a greedy maximum search after its resulting reversals.
 *  @param userdata Caller-supplied context.
 *  @param prefix Length of the searched prefix.
 *  @param maximum_index Index of the first maximum before any reversals.
 *  @param flip_begin Inclusive index of the first reversal of this step.
 *  @param flip_end Exclusive index of the last reversal, or flip_begin when there were none.
 *  @param values Array after the step, valid for the duration of the call.
 *  @param count Number of values.
 *  @return DATAMUNGE_OK to continue or any error to stop. */
typedef datamunge_status (*datamunge_algorithms_PancakeStepObserver)(
    void* userdata, size_t prefix, size_t maximum_index, size_t flip_begin, size_t flip_end,
    const int* values, size_t count);

/** @brief Sort integers in place with greedy prefix reversals, choosing the first maximum.
 *  @param values Array to sort.
 *  @param count Number of values.
 *  @param flip Optional reversal observer.
 *  @param userdata Context passed to the observer.
 *  @return DATAMUNGE_OK or a callback error. On failure the array retains the current state. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_pancake_sort(
    int* values, size_t count, datamunge_algorithms_PancakeFlipObserver flip, void* userdata);

/** @brief Sort while emitting reversals and step states under a logical history budget.
 *  @param values Array to sort. The caller may copy its initial state before calling.
 *  @param count Number of values.
 *  @param max_entries Maximum logical history entries, or zero for no policy limit.
 *                     The budget includes the initial array, each reversal snapshot,
 *                     and one record plus an array snapshot per executed search.
 *  @param flip Optional reversal observer.
 *  @param step Optional search observer.
 *  @param userdata Context passed to both observers.
 *  @return DATAMUNGE_OK, DATAMUNGE_LENGTH_ERROR for history size or limit, or a callback error.
 *          On failure the array retains the current state. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_pancake_sort_trace(
    int* values, size_t count, size_t max_entries, datamunge_algorithms_PancakeFlipObserver flip,
    datamunge_algorithms_PancakeStepObserver step, void* userdata);

DATAMUNGE_C_END
#endif
