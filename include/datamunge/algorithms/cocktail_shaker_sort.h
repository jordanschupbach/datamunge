/** @file cocktail_shaker_sort.h
 *  @brief Stable bidirectional adjacent-exchange sort (C++: exchange_sorts.hpp). */
#ifndef DATAMUNGE_ALGORITHMS_COCKTAIL_SHAKER_SORT_H
#define DATAMUNGE_ALGORITHMS_COCKTAIL_SHAKER_SORT_H

#include <stdbool.h>
#include <stddef.h>
#include <datamunge/base/status.h>

DATAMUNGE_C_BEGIN

/** @brief Bounds and actual work for one completed directional pass. */
typedef struct datamunge_algorithms_CocktailSortPass {
  bool forward;           /**< True for ascending pair indices. */
  size_t lo;              /**< Inclusive lower bound on entry. */
  size_t hi;              /**< Inclusive upper bound on entry. */
  size_t next_lo;         /**< Inclusive lower bound after the pass. */
  size_t next_hi;         /**< Inclusive upper bound after the pass. */
  size_t key_comparisons; /**< Strict greater-than comparisons. */
  size_t swaps;           /**< Adjacent exchanges. */
  bool stopped;           /**< True for the terminal zero-swap pass. */
} datamunge_algorithms_CocktailSortPass;

/** @brief Observe a completed pass, including the terminal scan.
 *  @param userdata Context supplied by the caller.
 *  @param pass Bounds and work for this pass.
 *  @param values Current array.
 *  @param indices Current original positions, carried by the actual exchanges.
 *  @param count Length of both arrays. The views are valid for the call.
 *  @return DATAMUNGE_OK to continue or an error to stop. */
typedef datamunge_status (*datamunge_algorithms_CocktailSortObserver)(
    void* userdata, datamunge_algorithms_CocktailSortPass pass, const int* values, const size_t* indices, size_t count);

/** @brief Stably sort signed integers in place with alternating adjacent scans.
 *  @param values Array to sort.
 *  @param count Number of values. */
DATAMUNGE_C_API void datamunge_algorithms_cocktail_shaker_sort(int* values, size_t count);

/** @brief Sort with a positive directional pass limit and optional pass observer.
 *  @param values Mutable input and sorted output on success.
 *  @param count Number of values and indices.
 *  @param max_passes Maximum scans, including the terminal scan.
 *  @param indices Caller-owned array initialized to identity by this call.
 *  @param observer Optional observer.
 *  @param userdata Context passed to the observer.
 *  @param key_comparisons Optional output for total comparisons on success.
 *  @param swaps Optional output for total swaps on success.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for a zero limit, DATAMUNGE_LENGTH_ERROR
 *          when another pass would exceed the limit, DATAMUNGE_OVERFLOW, or a callback error.
 *          On mid-sort failure the arrays retain the state reached so far. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_cocktail_shaker_sort_trace(
    int* values, size_t count, size_t max_passes, size_t* indices, datamunge_algorithms_CocktailSortObserver observer,
    void* userdata, size_t* key_comparisons, size_t* swaps);

DATAMUNGE_C_END
#endif
