/** @file binary_search.h
 *  @brief Instrumented closed-interval binary search on ascending int arrays.
 *
 *  C++: datamunge/algorithms/binary_search.hpp wraps this API (binary_search, binary_search_trace).
 */
#ifndef DATAMUNGE_ALGORITHMS_BINARY_SEARCH_H
#define DATAMUNGE_ALGORITHMS_BINARY_SEARCH_H

#include <datamunge/algorithms/search_result.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief One midpoint inspection; values are snapshots before either bound is updated. */
typedef struct datamunge_algorithms_BinarySearchProbe {
  ptrdiff_t lo;    /**< Inclusive lower candidate index before this probe. */
  ptrdiff_t hi;    /**< Inclusive upper candidate index before this probe. */
  ptrdiff_t index; /**< Lower midpoint lo + (hi - lo) / 2. */
  int value;       /**< Value at the probed index. */
} datamunge_algorithms_BinarySearchProbe;

/** @brief Search answer and its probe snapshots. Release with datamunge_algorithms_BinarySearchTrace_free(). */
typedef struct datamunge_algorithms_BinarySearchTrace {
  datamunge_algorithms_SearchResult result;      /**< Match flag, index and probe count. */
  datamunge_algorithms_BinarySearchProbe* probes; /**< Library-allocated probes (NULL when none). */
  size_t probe_count;                             /**< Number of probes. */
} datamunge_algorithms_BinarySearchTrace;

/** @brief Releases the probes of @p trace and zeroes it (NULL is allowed).
 *  @param trace The trace. */
DATAMUNGE_C_API void datamunge_algorithms_BinarySearchTrace_free(datamunge_algorithms_BinarySearchTrace* trace);

/** @brief Finds @p key in the nondecreasing array @p a (sortedness is not checked).
 *  Returns the first equal midpoint encountered; an empty array gives an absent result.
 *  @param a The array (may be NULL when n is 0).
 *  @param n Its length.
 *  @param key The key.
 *  @return The search result (index -1 when absent). Cannot fail. */
DATAMUNGE_C_API datamunge_algorithms_SearchResult datamunge_algorithms_binary_search(const int* a, size_t n, int key);

/** @brief As datamunge_algorithms_binary_search(), recording each probe.
 *  @param a The array (may be NULL when n is 0).
 *  @param n Its length.
 *  @param key The key.
 *  @param out Receives the trace; release with datamunge_algorithms_BinarySearchTrace_free().
 *  @return DATAMUNGE_OK, or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_binary_search_trace(const int* a, size_t n, int key,
                                                                          datamunge_algorithms_BinarySearchTrace* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_BINARY_SEARCH_H */
