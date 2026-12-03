/** @file search_result_test.c
 *  @brief The C SearchResult record: default values and field layout. */
#include <datamunge/algorithms/search_result.h>

#include "../check.h"

int main(void) {
  datamunge_algorithms_SearchResult r = datamunge_algorithms_SearchResult_default();
  CHECK(!r.found);
  CHECK(r.index == -1);
  CHECK(r.probes == 0);
  r.found = true;
  r.index = 3;
  r.probes = 2;
  datamunge_algorithms_SearchResult copy = r;
  CHECK(copy.found && copy.index == 3 && copy.probes == 2);
  return check_finish();
}
