/* C tests for datamunge/algorithms/topological_sort.h */
#include <datamunge/algorithms/topological_sort.h>
#include <string.h>

#include "../check.h"

int main(void) {
  /* 0 -> 1 -> 3, 0 -> 2 -> 3 */
  const datamunge_algorithms_TopologicalEdge e[4] = {{0, 1}, {0, 2}, {1, 3}, {2, 3}};
  datamunge_algorithms_TopologicalRun r;
  bool ok = false;
  CHECK_OK(datamunge_algorithms_topological_sort_trace(4, e, 4, NULL, &r));
  CHECK(r.is_dag && r.emitted_count == 4 && r.emitted[0] == 0 && r.emitted[1] == 1 && r.emitted[3] == 3);
  CHECK(r.levels[3] == 2 && r.initial_indegree[3] == 2 && r.remaining_indegree[3] == 0 && r.positions[2] == 2);
  CHECK(r.edge_visits == 4 && r.enqueues == 4);
  CHECK(strcmp(r.steps[0].action, "source") == 0 && r.steps[0].ready == 1 && strcmp(r.steps[1].action, "emit") == 0);
  CHECK_OK(datamunge_algorithms_is_topological_order(4, e, 4, r.emitted, 4, &ok));
  CHECK(ok);
  datamunge_algorithms_TopologicalRun_free(&r);
  datamunge_algorithms_TopologicalRun_free(NULL);

  const size_t bad_order[4] = {1, 0, 2, 3}, dup[4] = {0, 0, 2, 3};
  CHECK_OK(datamunge_algorithms_is_topological_order(4, e, 4, bad_order, 4, &ok));
  CHECK(!ok);
  CHECK_OK(datamunge_algorithms_is_topological_order(4, e, 4, dup, 4, &ok));
  CHECK(!ok);
  CHECK_OK(datamunge_algorithms_is_topological_order(4, e, 4, dup, 3, &ok));
  CHECK(!ok);

  const datamunge_algorithms_TopologicalEdge cyc[3] = {{0, 1}, {1, 2}, {2, 1}};
  CHECK_OK(datamunge_algorithms_topological_sort_trace(3, cyc, 3, NULL, &r));
  CHECK(!r.is_dag && r.emitted_count == 1 && r.positions[1] == 3 && r.remaining_indegree[1] == 1);
  CHECK(strcmp(r.steps[r.step_count - 1].action, "cycle") == 0 && r.steps[r.step_count - 1].vertex == 3);
  datamunge_algorithms_TopologicalRun_free(&r);

  CHECK_OK(datamunge_algorithms_topological_sort_run(0, NULL, 0, NULL, &r));
  CHECK(r.is_dag && r.emitted_count == 0);
  datamunge_algorithms_TopologicalRun_free(&r);

  CHECK_STATUS(datamunge_algorithms_topological_sort_run(3, e, 4, NULL, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "topological endpoint");
  datamunge_algorithms_TopologicalOptions o = datamunge_algorithms_TopologicalOptions_default();
  o.max_edges = 3;
  CHECK_STATUS(datamunge_algorithms_topological_sort_run(4, e, 4, &o, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "topological complete geometry");
  o = datamunge_algorithms_TopologicalOptions_default();
  o.max_records = 2;
  CHECK_STATUS(datamunge_algorithms_topological_sort_trace(4, e, 4, &o, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "topological history");
  return check_finish();
}
