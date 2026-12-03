/* C tests for algorithms/prim.h. */
#include <datamunge/algorithms/prim.h>

#include "../check.h"

int main(void) {
  const datamunge_algorithms_PrimOptions def = {10000000, 1000000};
  const datamunge_algorithms_WeightedEdge e[] = {{0, 1, 4}, {0, 2, 1}, {1, 2, 2}, {1, 3, 5}, {2, 3, 8}};
  datamunge_algorithms_PrimRun r;
  CHECK_OK(datamunge_algorithms_prim_run(5, e, 5, 0, def, &r));
  CHECK(r.tree.edge_count == 3 && r.tree.total_weight == 8 && !r.tree.is_connected && r.reached == 4);
  CHECK(r.tree.edges[0].u == 0 && r.tree.edges[0].v == 2 && r.tree.edges[1].u == 2 && r.tree.edges[1].v == 1);
  CHECK(r.operations == r.pushes + r.pops + r.adjacency_entries && r.pops == r.pushes);
  CHECK(r.stale == r.pops - 3);
  datamunge_algorithms_PrimRun_free(&r);
  CHECK_OK(datamunge_algorithms_prim_run(4, e, 5, 3, def, &r));
  CHECK(r.tree.is_connected && r.tree.total_weight == 8 && r.tree.edges[0].u == 3 && r.tree.edges[0].v == 1);
  datamunge_algorithms_PrimRun_free(&r);

  datamunge_algorithms_PrimTrace t;
  CHECK_OK(datamunge_algorithms_prim_trace(4, e, 5, 0, def, &t));
  CHECK(t.start == 0 && t.event_count == t.run.pushes + t.run.pops && t.events[0].push && t.events[0].to == 1);
  datamunge_algorithms_PrimTrace_free(&t);
  const datamunge_algorithms_PrimOptions few = {0, 3};
  CHECK_STATUS(datamunge_algorithms_prim_trace(4, e, 5, 0, few, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "prim history cap");
  const datamunge_algorithms_PrimOptions ops = {4, 0};
  CHECK_STATUS(datamunge_algorithms_prim_run(4, e, 5, 0, ops, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "prim selected work cap");
  CHECK_STATUS(datamunge_algorithms_prim_run(4, e, 5, 4, def, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "prim start out of range");
  CHECK_STATUS(datamunge_algorithms_prim_run(3, e, 5, 0, def, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "prim invalid edge");
  const datamunge_algorithms_WeightedEdge big[] = {{0, 1, 1.5e308}, {1, 2, 1.5e308}};
  CHECK_STATUS(datamunge_algorithms_prim_run(3, big, 2, 0, def, &r), DATAMUNGE_OVERFLOW);
  CHECK_OK(datamunge_algorithms_prim_run(1, NULL, 0, 0, def, &r));
  CHECK(r.tree.is_connected && r.tree.edge_count == 0);
  datamunge_algorithms_PrimRun_free(&r);
  datamunge_algorithms_PrimTrace_free(NULL);
  datamunge_algorithms_PrimRun_free(NULL);
  return check_finish();
}
