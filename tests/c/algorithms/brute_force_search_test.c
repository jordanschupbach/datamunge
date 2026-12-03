/* C tests for datamunge/algorithms/brute_force_search.h. */
#include <datamunge/algorithms/brute_force_search.h>
#include <datamunge/base/alloc.h>

#include <stdint.h>

#include "../check.h"

int main(void) {
  /* 0->1->2 and the direct arc 0->2 listed last: the first goal (3 vertices) is replaced. */
  const size_t e[] = {0, 1, 1, 2, 0, 2};
  datamunge_algorithms_BasicPathResult r;
  CHECK_OK(datamunge_algorithms_brute_force_search(3, e, 3, 0, 2, &r));
  CHECK(r.found && r.path_size == 2 && r.path[0] == 0 && r.path[1] == 2 && r.expanded == 4);
  datamunge_algorithms_BasicPathResult_free(&r);
  CHECK(r.path == NULL && !r.found);
  CHECK_OK(datamunge_algorithms_brute_force_search(3, e, 3, 2, 0, &r));
  CHECK(!r.found && r.path_size == 0 && r.expanded == 1);
  datamunge_algorithms_BasicPathResult_free(&r);
  CHECK_OK(datamunge_algorithms_brute_force_search(1, NULL, 0, 0, 0, &r));
  CHECK(r.found && r.path_size == 1 && r.expanded == 1);
  datamunge_algorithms_BasicPathResult_free(&r);
  CHECK_STATUS(datamunge_algorithms_brute_force_search(0, NULL, 0, 0, 0, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "search: terminal");
  const size_t bad[] = {0, 5};
  CHECK_STATUS(datamunge_algorithms_brute_force_search(3, bad, 1, 0, 2, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "search: endpoint");

  datamunge_algorithms_BruteForceTrace t;
  datamunge_algorithms_BruteForceTraceOptions o = {0, true};
  CHECK_OK(datamunge_algorithms_brute_force_search_trace(3, e, 3, 0, 2, o, &t));
  CHECK(t.step_count == 4 && t.result.expanded == 4 && t.paths_recorded);
  CHECK(t.steps[2].goal && t.steps[2].improved && t.steps[2].depth == 2 && t.steps[2].parent == 1);
  CHECK(t.steps[2].path_size == 3 && t.path_values[t.steps[2].path_offset + 2] == 2);
  CHECK(t.steps[3].improved && t.steps[3].incumbent_vertices_before == 3 && t.steps[3].incumbent_vertices_after == 2);
  CHECK(t.goal_visits == 2 && t.improvements == 2 && t.edges_examined == 3 && t.max_depth == 2);
  CHECK(t.steps[0].edges_examined == 2 && t.steps[1].edges_examined == 1);
  datamunge_algorithms_BruteForceTrace_free(&t);
  o.record_paths = false;
  o.max_visits = 3;
  CHECK_STATUS(datamunge_algorithms_brute_force_search_trace(3, e, 3, 0, 2, o, &t), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "brute-force search visit budget exhausted");
  CHECK(t.steps == NULL && t.step_count == 0);
  o.max_visits = 4;
  CHECK_OK(datamunge_algorithms_brute_force_search_trace(3, e, 3, 0, 2, o, &t));
  CHECK(t.path_values_size == 0 && !t.paths_recorded && t.steps[3].path_size == 0);
  datamunge_algorithms_BruteForceTrace_free(&t);
  /* A cycle back to the start is rejected; a pruned prefix is counted. */
  o.max_visits = 0;
  const size_t cyc[] = {0, 1, 1, 0, 1, 2, 1, 3, 0, 2};
  CHECK_OK(datamunge_algorithms_brute_force_search_trace(4, cyc, 5, 0, 2, o, &t));
  CHECK(t.result.path_size == 2 && t.cycle_rejections == 1 && t.bound_prunes == 1);
  datamunge_algorithms_BruteForceTrace_free(&t);

  size_t* arcs = NULL;
  size_t count = 0;
  CHECK_OK(datamunge_algorithms_complete_directed_graph_edges(3, &arcs, &count));
  CHECK(count == 6 && arcs[0] == 0 && arcs[1] == 1 && arcs[10] == 2 && arcs[11] == 1);
  datamunge_free(arcs);
  CHECK_OK(datamunge_algorithms_complete_directed_graph_edges(1, &arcs, &count));
  CHECK(count == 0 && arcs == NULL);
  CHECK_STATUS(datamunge_algorithms_complete_directed_graph_edges(SIZE_MAX, &arcs, &count), DATAMUNGE_OVERFLOW);
  CHECK_STR(datamunge_last_error(), "complete directed graph arc count exceeds size_t");
  CHECK_STATUS(datamunge_algorithms_complete_directed_graph_edges((size_t)1 << 31, &arcs, &count), DATAMUNGE_LENGTH_ERROR);
  return check_finish();
}
