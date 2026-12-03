/** @file unweighted_search_result.c
 *  @brief Release of datamunge_algorithms_UnweightedSearchResult (see unweighted_search_result.h). */
#include <datamunge/algorithms/unweighted_search_result.h>
#include <datamunge/base/alloc.h>

#include <string.h>

void datamunge_algorithms_UnweightedSearchResult_free(datamunge_algorithms_UnweightedSearchResult* r) {
  if (!r) return;
  datamunge_free(r->path);
  datamunge_free(r->order);
  memset(r, 0, sizeof *r);
}
