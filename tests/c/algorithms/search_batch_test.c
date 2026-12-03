/** @file search_batch_test.c
 *  @brief C tests for search_batch.h. */
#include "../check.h"
#include <datamunge/algorithms/search_batch.h>

int main(void) {
  const size_t e[] = {0, 1, 0, 2, 1, 3, 2, 4, 4, 5, 3, 5};
  const size_t e2[] = {0, 1, 0, 2, 1, 3, 2, 4};
  const double h[] = {3, 2, 1, 1, 1, 0};
  const double h2[] = {2, 0, 3, 0, 0};
  const size_t bad[] = {0, 9};
  datamunge_algorithms_UnweightedSearchResult r;
  CHECK_OK(datamunge_algorithms_backtracking_search(6, e, 6, 0, 5, true, &r));
  CHECK(r.found && r.path_size == 4 && r.path[0] == 0 && r.path[1] == 1 && r.path[3] == 5);
  CHECK(r.order_size == 4);
  datamunge_algorithms_UnweightedSearchResult_free(&r);
  CHECK_OK(datamunge_algorithms_backtracking_search(6, e, 6, 5, 0, true, &r));
  CHECK(!r.found && r.path_size == 0 && r.order_size == 1);
  datamunge_algorithms_UnweightedSearchResult_free(&r);

  CHECK_OK(datamunge_algorithms_best_first_search(6, e, 6, 0, 5, h, 6, true, &r));
  CHECK(r.found && r.path_size == 4 && r.path[1] == 2 && r.path[2] == 4);
  CHECK(r.order[0] == 0 && r.order[1] == 2);
  datamunge_algorithms_UnweightedSearchResult_free(&r);

  CHECK_OK(datamunge_algorithms_beam_search(6, e, 6, 0, 5, h, 6, 2, true, &r));
  CHECK(r.found && r.path[r.path_size - 1] == 5);
  datamunge_algorithms_UnweightedSearchResult_free(&r);
  /* width 1 prunes 0-2; the stack resumes it */
  CHECK_OK(datamunge_algorithms_beam_search(5, e2, 4, 0, 4, h2, 5, 1, true, &r));
  CHECK(!r.found);
  datamunge_algorithms_UnweightedSearchResult_free(&r);
  CHECK_OK(datamunge_algorithms_beam_stack_search(5, e2, 4, 0, 4, h2, 5, 1, true, &r));
  CHECK(r.found && r.path_size == 3 && r.path[1] == 2 && r.path[2] == 4);
  datamunge_algorithms_UnweightedSearchResult_free(&r);

  CHECK_OK(datamunge_algorithms_bidirectional_search(6, e, 6, 0, 5, &r));
  CHECK(r.found && r.path_size == 4 && r.order_size == 4);
  datamunge_algorithms_UnweightedSearchResult_free(&r);

  CHECK_STATUS(datamunge_algorithms_backtracking_search(6, e, 6, 0, 6, true, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "search: terminal out of range");
  CHECK_STATUS(datamunge_algorithms_backtracking_search(6, bad, 1, 0, 5, true, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "search: endpoint out of range");
  CHECK_STATUS(datamunge_algorithms_best_first_search(6, e, 6, 0, 5, h, 5, true, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "best_first: heuristic size");
  CHECK_STATUS(datamunge_algorithms_beam_stack_search(6, e, 6, 0, 5, h, 6, 0, true, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "beam_stack: invalid parameter");
  return check_finish();
}
