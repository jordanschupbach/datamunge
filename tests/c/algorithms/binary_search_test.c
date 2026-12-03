/* C tests for algorithms/binary_search.h. */
#include <datamunge/algorithms/binary_search.h>
#include <limits.h>

#include "../check.h"

int main(void) {
  const int a[] = {1, 3, 5, 7, 9, 11, 13, 15, 17, 19};
  datamunge_algorithms_SearchResult r = datamunge_algorithms_binary_search(a, 10, 13);
  CHECK(r.found && r.index == 6 && r.probes == 4);
  r = datamunge_algorithms_binary_search(a, 10, 4);
  CHECK(!r.found && r.index == -1);
  CHECK(r.probes <= 4);
  r = datamunge_algorithms_binary_search(NULL, 0, 4);
  CHECK(!r.found && r.index == -1 && r.probes == 0);
  r = datamunge_algorithms_binary_search(a, 10, INT_MIN);
  CHECK(!r.found && r.probes == 3);

  const int b[] = {1, 3, 5};
  datamunge_algorithms_BinarySearchTrace t;
  CHECK_OK(datamunge_algorithms_binary_search_trace(b, 3, 5, &t));
  CHECK(t.result.found && t.result.index == 2 && t.probe_count == 2 && t.result.probes == 2);
  CHECK(t.probes[0].lo == 0 && t.probes[0].hi == 2 && t.probes[0].index == 1 && t.probes[0].value == 3);
  CHECK(t.probes[1].lo == 2 && t.probes[1].hi == 2 && t.probes[1].index == 2 && t.probes[1].value == 5);
  datamunge_algorithms_BinarySearchTrace_free(&t);
  CHECK(t.probes == NULL && t.probe_count == 0);
  CHECK_OK(datamunge_algorithms_binary_search_trace(b, 3, 4, &t));
  CHECK(!t.result.found && t.probe_count == 2);
  datamunge_algorithms_BinarySearchTrace_free(&t);
  CHECK_OK(datamunge_algorithms_binary_search_trace(NULL, 0, 4, &t));
  CHECK(t.probe_count == 0 && t.probes == NULL);
  datamunge_algorithms_BinarySearchTrace_free(&t);
  datamunge_algorithms_BinarySearchTrace_free(NULL);
  return check_finish();
}
