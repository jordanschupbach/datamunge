/* C tests for algorithms/kruskal.h. */
#include <datamunge/algorithms/kruskal.h>

#include "../check.h"

int main(void) {
  const datamunge_algorithms_WeightedEdge e[] = {{0, 1, 4}, {0, 2, 1}, {1, 2, 2}, {1, 3, 5}, {2, 3, 8}, {0, 3, 5}};
  datamunge_algorithms_KruskalOutcome o;
  CHECK_OK(datamunge_algorithms_kruskal_work(4, e, 6, &o));
  CHECK(o.result.edge_count == 3 && o.result.total_weight == 8 && o.result.is_connected);
  /* ties keep input order: (1,3,5) before (0,3,5) */
  CHECK(o.result.edges[0].v == 2 && o.result.edges[1].u == 1 && o.result.edges[2].u == 1 && o.result.edges[2].v == 3);
  CHECK(o.work.input_edges == 6 && o.work.scanned_edges == 4 && o.work.accepted_edges == 3);
  CHECK(o.work.cycle_rejections == 1 && o.work.find_calls == 8);
  datamunge_algorithms_KruskalOutcome_free(&o);
  CHECK_OK(datamunge_algorithms_kruskal_work(5, e, 6, &o));
  CHECK(!o.result.is_connected && o.work.scanned_edges == 6);
  datamunge_algorithms_KruskalOutcome_free(&o);
  CHECK_OK(datamunge_algorithms_kruskal_work(0, NULL, 0, &o));
  CHECK(o.result.is_connected && o.result.edge_count == 0);
  datamunge_algorithms_KruskalOutcome_free(&o);

  datamunge_algorithms_KruskalTrace t;
  CHECK_OK(datamunge_algorithms_kruskal_trace(4, e, 6, 0, &t));
  CHECK(t.input_count == 6 && t.step_count == 4 && t.captured_entries == 10);
  CHECK(t.steps[0].input_index == 1 && t.steps[0].accepted && t.steps[0].components_after == 3);
  CHECK(!t.steps[2].accepted && t.steps[3].components_after == 1);
  datamunge_algorithms_KruskalTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_kruskal_trace(4, e, 6, 9, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "kruskal capture limit exceeded");
  CHECK_STATUS(datamunge_algorithms_kruskal_work(3, e, 6, &o), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "kruskal requires valid endpoints and finite weights");
  datamunge_algorithms_KruskalTrace_free(NULL);
  datamunge_algorithms_KruskalOutcome_free(NULL);
  return check_finish();
}
