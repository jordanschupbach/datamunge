/* C tests for datamunge/algorithms/basic_path_result.h. */
#include <datamunge/algorithms/basic_path_result.h>

#include "../check.h"

int main(void) {
  datamunge_algorithms_BasicPathResult r = {NULL, 0, 0, false};
  r.path = datamunge_alloc(3 * sizeof *r.path);
  CHECK(r.path != NULL);
  r.path[0] = 0;
  r.path[1] = 1;
  r.path[2] = 2;
  r.path_size = 3;
  r.expanded = 3;
  r.found = true;
  CHECK(r.path[2] == 2);
  datamunge_algorithms_BasicPathResult_free(&r);
  CHECK(r.path == NULL && r.path_size == 0 && r.expanded == 0 && !r.found);
  datamunge_algorithms_BasicPathResult_free(NULL);
  return check_finish();
}
