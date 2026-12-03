/** @file unweighted_search_result.h
 *  @brief Owned path/order result shared by the unweighted graph searchers' C APIs.
 *
 *  C++: datamunge/algorithms/unweighted_search_result.hpp (UnweightedSearchResult) has the
 *  same fields as std::vector members.
 */
#ifndef DATAMUNGE_ALGORITHMS_UNWEIGHTED_SEARCH_RESULT_H
#define DATAMUNGE_ALGORITHMS_UNWEIGHTED_SEARCH_RESULT_H

#include <datamunge/base/export.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Library-owned path, producer-specific traversal order and success flag. Release with
 *         datamunge_algorithms_UnweightedSearchResult_free(). */
typedef struct datamunge_algorithms_UnweightedSearchResult {
  size_t* path;      /**< Start-to-goal vertex path (NULL when empty). */
  size_t path_size;  /**< Number of path vertices. */
  size_t* order;     /**< Producer-specific traversal sequence (NULL when empty). */
  size_t order_size; /**< Number of order entries. */
  bool found;        /**< Whether the requested goal was reached. */
} datamunge_algorithms_UnweightedSearchResult;

/** @brief Releases a result's arrays and zeroes it (NULL is accepted).
 *  @param r The result. */
DATAMUNGE_C_API void datamunge_algorithms_UnweightedSearchResult_free(datamunge_algorithms_UnweightedSearchResult* r);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_UNWEIGHTED_SEARCH_RESULT_H */
