/** @file edmonds_karp_test.c
 *  @brief The C Edmonds-Karp kernels: flow value, edge flows, cut, work, trace records and errors. */
#include <datamunge/algorithms/edmonds_karp.h>
#include <math.h>
#include <stdint.h>

#include "../check.h"

int main(void) {
  /* Classic diamond: 0->1 (3), 0->2 (2), 1->2 (1), 1->3 (2), 2->3 (3). Max flow 5. */
  const datamunge_algorithms_FlowEdge e[5] = {{0, 1, 3}, {0, 2, 2}, {1, 2, 1}, {1, 3, 2}, {2, 3, 3}};
  datamunge_algorithms_MaxFlowResult r;
  datamunge_algorithms_EdmondsKarpWork w;
  CHECK_OK(datamunge_algorithms_edmonds_karp(4, e, 5, 0, 3, &r, &w));
  CHECK(r.max_flow == 5 && r.edge_count == 5 && r.min_cut_size == 1 && r.min_cut_source_side[0] == 0);
  CHECK(r.edge_flow[0] == 3 && r.edge_flow[1] == 2 && r.edge_flow[3] == 2 && r.edge_flow[4] == 3);
  CHECK(w.bfs_calls == w.augmentations + 1 && w.max_path_edges >= 2);
  datamunge_algorithms_MaxFlowResult_free(&r);
  CHECK(r.edge_flow == NULL);
  CHECK_OK(datamunge_algorithms_edmonds_karp(4, e, 5, 0, 3, &r, NULL));
  datamunge_algorithms_MaxFlowResult_free(&r);

  datamunge_algorithms_EdmondsKarpTrace t;
  CHECK_OK(datamunge_algorithms_edmonds_karp_trace(4, e, 5, 0, 3, 0, &t));
  CHECK(t.search_count == t.work.bfs_calls && t.augmentation_count == t.work.augmentations);
  CHECK(t.search_levels[0] == 0 && t.search_parents[0] == SIZE_MAX && t.searches[0].flow_before == 0);
  CHECK(t.augmentations[0].path_begin == 0 && t.augmentations[0].path_count == 2 && t.path_arcs[0].from == 0);
  CHECK(t.path_arc_count == t.work.path_arc_updates && t.result.max_flow == 5);
  size_t base = 0;
  CHECK_OK(datamunge_algorithms_edmonds_karp_trace_base_entries(4, 5, &base));
  CHECK(base == 15);
  datamunge_algorithms_EdmondsKarpTrace_free(&t);
  CHECK(t.searches == NULL);

  CHECK_STATUS(datamunge_algorithms_edmonds_karp_trace(4, e, 5, 0, 3, 14, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Edmonds-Karp: initial capture limit exceeded");
  CHECK_STATUS(datamunge_algorithms_edmonds_karp_trace(4, e, 5, 0, 3, 20, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Edmonds-Karp: capture limit exceeded");
  CHECK_STATUS(datamunge_algorithms_edmonds_karp(4, e, 5, 3, 3, &r, &w), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Edmonds-Karp: distinct valid terminals required");
  const datamunge_algorithms_FlowEdge bad[1] = {{0, 1, -1}};
  CHECK_STATUS(datamunge_algorithms_edmonds_karp(2, bad, 1, 0, 1, &r, &w), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Edmonds-Karp: invalid finite capacity edge");
  CHECK_STATUS(datamunge_algorithms_edmonds_karp_trace_base_entries(1, 0, &base), DATAMUNGE_INVALID_ARGUMENT);
  const datamunge_algorithms_FlowEdge big[2] = {{0, 1, 1e308}, {0, 1, 1e308}};
  CHECK_STATUS(datamunge_algorithms_edmonds_karp(2, big, 2, 0, 1, &r, &w), DATAMUNGE_OVERFLOW);
  CHECK(r.edge_flow == NULL);
  const datamunge_algorithms_FlowEdge none[1] = {{1, 0, 4}};
  CHECK_OK(datamunge_algorithms_edmonds_karp(2, none, 1, 0, 1, &r, &w));
  CHECK(r.max_flow == 0 && r.edge_flow[0] == 0 && w.bfs_calls == 1);
  datamunge_algorithms_MaxFlowResult_free(&r);
  return check_finish();
}
