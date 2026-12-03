/** @file gabow_scc_test.c
 *  @brief C tests for datamunge/algorithms/gabow_scc.h. */
#include <datamunge/algorithms/gabow_scc.h>
#include <string.h>

#include "../check.h"

int main(void) {
  size_t widths[DATAMUNGE_ALGORITHMS_GABOW_EXAMPLE_VERTICES];
  int nb[DATAMUNGE_ALGORITHMS_GABOW_EXAMPLE_EDGES];
  datamunge_algorithms_gabow_scc_example_graph(widths, nb);
  const int* rows[8];
  size_t at = 0;
  for (int u = 0; u < 8; ++u) {
    rows[u] = nb + at;
    at += widths[u];
  }
  datamunge_algorithms_SccAdjacency adj = {rows, widths, 8};
  datamunge_algorithms_GabowResult r;
  CHECK_OK(datamunge_algorithms_gabow_scc_work(8, adj, &r));
  /* Components {0,1}, {2,3,4}, {5,6}, {7}; sinks close first. */
  const int* c = r.components;
  CHECK(c[0] == c[1] && c[2] == c[3] && c[3] == c[4] && c[5] == c[6] && c[7] == 0);
  CHECK(c[0] == 3 && c[2] == 2 && c[5] == 1);
  CHECK(r.work.visited_vertices == 8 && r.work.edges_examined == 10 && r.work.component_closures == 4);
  CHECK(r.work.event_count == 10 + 4 * 8);

  bool same = false;
  const int relabeled[8] = {9, 9, 5, 5, 5, 0, 0, 7};
  CHECK_OK(datamunge_algorithms_scc_same_partition(r.components, 8, relabeled, 8, &same));
  CHECK(same);
  const int merged[8] = {9, 9, 5, 5, 5, 0, 0, 0};
  CHECK_OK(datamunge_algorithms_scc_same_partition(r.components, 8, merged, 8, &same));
  CHECK(!same);
  CHECK_OK(datamunge_algorithms_scc_same_partition(r.components, 8, merged, 7, &same));
  CHECK(!same);
  const int negative[1] = {-1};
  CHECK_STATUS(datamunge_algorithms_scc_same_partition(negative, 1, merged, 7, &same), DATAMUNGE_INVALID_ARGUMENT);

  datamunge_algorithms_SccSummary s;
  CHECK_OK(datamunge_algorithms_scc_summary(adj, r.components, 8, &s));
  CHECK(s.group_count == 4 && s.cross_edges == 3 && s.unique_cross_edges == 3 && s.internal_edges == 7);
  CHECK(s.reverse_topological && s.labels[0] == 0 && s.group_offsets[4] == 8);
  datamunge_algorithms_SccSummary_free(&s);
  datamunge_algorithms_GabowResult_free(&r);

  datamunge_algorithms_GabowTrace t;
  CHECK_OK(datamunge_algorithms_gabow_scc_trace(8, adj, 0, &t));
  CHECK(t.event_count == 42 && t.events[0].kind == DATAMUNGE_ALGORITHMS_GABOW_ENTER && t.events[0].stack_count == 1);
  CHECK(strcmp(datamunge_algorithms_gabow_event_kind_name(t.events[t.event_count - 1].kind), "finish") == 0);
  CHECK(t.adjacency_offsets[8] == 10);
  datamunge_algorithms_GabowTrace_free(&t);
  size_t entries = 0;
  CHECK_OK(datamunge_algorithms_gabow_scc_trace_entries(8, 10, &entries));
  CHECK(entries == 18 + 42 * 41);
  CHECK_STATUS(datamunge_algorithms_gabow_scc_trace(8, adj, 100, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Gabow trace admission quota");

  CHECK_STATUS(datamunge_algorithms_gabow_scc_work(7, adj, &r), DATAMUNGE_INVALID_ARGUMENT);
  nb[0] = 8;
  CHECK_STATUS(datamunge_algorithms_gabow_scc_work(8, adj, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Gabow endpoint out of range");
  return check_finish();
}
