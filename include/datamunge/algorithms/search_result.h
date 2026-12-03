/** @file search_result.h
 *  @brief Shared result record for integer sequence searchers.
 *
 *  C++: datamunge/algorithms/search_result.hpp (SearchResult) holds the same fields; the C
 *  ports of binary_search, jump_search, interpolation_search, ... return it.
 */
#ifndef DATAMUNGE_ALGORITHMS_SEARCH_RESULT_H
#define DATAMUNGE_ALGORITHMS_SEARCH_RESULT_H

#include <datamunge/base/export.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Outcome of an integer sequence search, with an element-probe count. An absent key
 *  has found=false and index=-1. Owns no input data. */
typedef struct datamunge_algorithms_SearchResult {
  bool found;      /**< Whether a matching element was located. */
  ptrdiff_t index; /**< Matching index in the searched representation; -1 when absent. */
  size_t probes;   /**< Number of element inspections recorded by the searcher. */
} datamunge_algorithms_SearchResult;

/** @brief The default record (not found, index -1, zero probes), like C++ `SearchResult{}`.
 *  @return The default record. */
DATAMUNGE_C_INLINE datamunge_algorithms_SearchResult datamunge_algorithms_SearchResult_default(void) {
  datamunge_algorithms_SearchResult r;
  r.found = false;
  r.index = -1;
  r.probes = 0;
  return r;
}

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGORITHMS_SEARCH_RESULT_H */
