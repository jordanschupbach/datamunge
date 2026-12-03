/** @file kosaraju_test.c
 *  @brief C tests for Kosaraju strongly connected components. */
#include <datamunge/algorithms/kosaraju.h>
#include "../check.h"

int main(void) {
  /* 0 -> 1 -> 2 -> 0, 2 -> 3, 3 -> 4 -> 3 */
  const size_t off[] = {0, 1, 2, 4, 5, 6};
  const int tg[] = {1, 2, 0, 3, 4, 3};
  int comp[5];
  datamunge_algorithms_KosarajuWork w;
  CHECK_OK(datamunge_algorithms_kosaraju_scc(5, off, 5, tg, comp, &w));
  CHECK(comp[0] == comp[1] && comp[1] == comp[2] && comp[3] == comp[4] && comp[0] != comp[3]);
  CHECK(comp[0] == 0 && comp[3] == 1);
  CHECK(w.first_roots == 1 && w.first_edge_tests == 6 && w.finishes == 5 && w.second_roots == 2);
  CHECK(w.second_edge_tests == 6 && w.assignments == 5);
  CHECK_OK(datamunge_algorithms_kosaraju_scc(5, off, 5, tg, comp, NULL));

  datamunge_algorithms_KosarajuTrace t;
  CHECK_OK(datamunge_algorithms_kosaraju_trace(5, off, 5, tg, 1000000, &t));
  CHECK(t.vertex_count == 5 && t.finish_order[4] == 0);
  CHECK(t.transpose_offsets[5] == 6 && t.transpose_targets[t.transpose_offsets[0]] == 2);
  CHECK(t.event_count == 5 + 6 + 5 + 5 + 6);
  CHECK(t.captured_entries == 5 + 6 + t.event_count);
  CHECK(t.events[0].kind == DATAMUNGE_ALGORITHMS_SCC_DISCOVER && t.events[0].u == 0 && t.events[0].v == -1);
  datamunge_algorithms_KosarajuTrace_free(&t);
  CHECK(t.events == NULL);

  CHECK_STATUS(datamunge_algorithms_kosaraju_trace(5, off, 5, tg, 12, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "SCC trace quota");
  CHECK(t.component == NULL);
  CHECK_STATUS(datamunge_algorithms_kosaraju_scc(4, off, 5, tg, comp, NULL), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "SCC graph shape");
  const int bad[] = {1, 2, 0, 3, 5, 3};
  CHECK_STATUS(datamunge_algorithms_kosaraju_scc(5, off, 5, bad, comp, NULL), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "SCC target");
  const size_t zero[] = {0};
  CHECK_OK(datamunge_algorithms_kosaraju_trace(0, zero, 0, NULL, 0, &t));
  CHECK(t.vertex_count == 0 && t.event_count == 0);
  datamunge_algorithms_KosarajuTrace_free(&t);
  datamunge_algorithms_KosarajuTrace_free(NULL);
  return check_finish();
}
