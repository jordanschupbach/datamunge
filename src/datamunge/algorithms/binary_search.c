/** @file binary_search.c
 *  @brief Shared closed-interval binary-search loop with optional midpoint recording.
 */
#include <datamunge/algorithms/binary_search.h>
#include <datamunge/base/alloc.h>

#include <string.h>

void datamunge_algorithms_BinarySearchTrace_free(datamunge_algorithms_BinarySearchTrace* trace) {
  if (!trace) return;
  datamunge_free(trace->probes);
  trace->probes = NULL;
  trace->probe_count = 0;
  trace->result = datamunge_algorithms_SearchResult_default();
}

/** @brief The search loop; @p probes (capacity >= 64 when non-NULL) receives the snapshots. */
static datamunge_algorithms_SearchResult search_loop(const int* a, size_t n, int key,
                                                     datamunge_algorithms_BinarySearchProbe* probes) {
  datamunge_algorithms_SearchResult result = datamunge_algorithms_SearchResult_default();
  ptrdiff_t lo = 0, hi = (ptrdiff_t)n - 1;
  while (lo <= hi) {
    const ptrdiff_t mid = lo + (hi - lo) / 2;
    const int value = a[(size_t)mid];
    if (probes) {
      datamunge_algorithms_BinarySearchProbe p = {lo, hi, mid, value};
      probes[result.probes] = p;
    }
    ++result.probes;
    if (value == key) {
      result.found = true;
      result.index = mid;
      return result;
    }
    if (value < key) lo = mid + 1;
    else hi = mid - 1;
  }
  return result;
}

datamunge_algorithms_SearchResult datamunge_algorithms_binary_search(const int* a, size_t n, int key) {
  return search_loop(a, n, key, NULL);
}

datamunge_status datamunge_algorithms_binary_search_trace(const int* a, size_t n, int key,
                                                          datamunge_algorithms_BinarySearchTrace* out) {
  /* At most floor(log2 n) + 1 <= 64 probes. */
  datamunge_algorithms_BinarySearchProbe buf[64];
  datamunge_algorithms_SearchResult r = search_loop(a, n, key, buf);
  datamunge_algorithms_BinarySearchProbe* probes = NULL;
  if (r.probes) {
    probes = (datamunge_algorithms_BinarySearchProbe*)datamunge_alloc(r.probes * sizeof *probes);
    if (!probes) return datamunge_error(DATAMUNGE_NO_MEMORY, "binary_search_trace: out of memory");
    memcpy(probes, buf, r.probes * sizeof *probes);
  }
  out->result = r;
  out->probes = probes;
  out->probe_count = r.probes;
  return DATAMUNGE_OK;
}
