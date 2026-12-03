/* C tests for algorithms/chu_liu_edmonds.h. */
#include <datamunge/algorithms/chu_liu_edmonds.h>
#include <datamunge/base/alloc.h>

#include "../check.h"

int main(void) {
  const datamunge_algorithms_WeightedEdge e[] = {{0, 1, 5}, {0, 2, 6}, {1, 2, 1}, {2, 1, 1}};
  datamunge_algorithms_DirectedBranchingResult r;
  CHECK_OK(datamunge_algorithms_chu_liu_edmonds(3, e, 4, 0, &r));
  CHECK(r.exists && r.total_weight == 6);
  CHECK_OK(datamunge_algorithms_chu_liu_edmonds(3, e, 4, 1, &r));
  CHECK(!r.exists && r.total_weight == 0);

  const datamunge_algorithms_BranchingOptions none = {0, 0};
  datamunge_algorithms_BranchingTrace t;
  CHECK_OK(datamunge_algorithms_chu_liu_edmonds_trace(3, e, 4, 0, none, 1, &t));
  CHECK(t.tree.size == 3 && t.tree.parent[0] == 0 && t.tree.parent[1] == 0 && t.tree.parent[2] == 1);
  CHECK(t.tree.incoming_edges[0] == DATAMUNGE_ALGORITHMS_NO_BRANCHING_EDGE && t.tree.incoming_edges[2] == 2);
  CHECK(t.phase_count == 2 && t.phases[0].cycle_count == 1 && t.phases[0].cycles[0].size == 2);
  CHECK(t.phases[0].component_count == 3 && t.phases[1].component == NULL && t.phases[1].vertex_count == 2);
  CHECK(t.phases[0].edge_count == 4 && t.phases[0].original_count == 3 && t.phases[0].added_cost == 2);
  CHECK(t.reduced_total == 6 && t.work.phases == 2 && t.work.cycles_contracted == 1);
  CHECK(t.work.incoming_edge_visits == 8 && t.work.reweight_edge_visits == 4 && t.work.saved_vertex_entries == 6);
  datamunge_algorithms_BranchingTrace_free(&t);
  CHECK_OK(datamunge_algorithms_chu_liu_edmonds_trace(3, e, 4, 0, none, 0, &t));
  CHECK(t.phases == NULL && t.phase_count == 0 && t.work.phases == 2 && t.tree.result.exists);
  datamunge_algorithms_BranchingTrace_free(&t);
  /* missing incoming arc: failure round recorded, empty tree */
  CHECK_OK(datamunge_algorithms_chu_liu_edmonds_trace(4, e, 4, 0, none, 1, &t));
  CHECK(!t.tree.result.exists && t.tree.size == 0 && t.phase_count == 1 && t.phases[0].missing_count == 1);
  CHECK(t.phases[0].missing_vertices[0] == 3);
  datamunge_algorithms_BranchingTrace_free(&t);

  const datamunge_algorithms_BranchingOptions one = {1, 0}, visits = {0, 5};
  CHECK_STATUS(datamunge_algorithms_chu_liu_edmonds_trace(3, e, 4, 0, one, 1, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "branching: phase cap exhausted");
  CHECK_STATUS(datamunge_algorithms_chu_liu_edmonds_trace(3, e, 4, 0, visits, 0, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "branching: edge-visit cap exhausted");
  CHECK_STATUS(datamunge_algorithms_chu_liu_edmonds(0, NULL, 0, 0, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "chu_liu_edmonds: root outside nonempty graph");
  CHECK_STATUS(datamunge_algorithms_chu_liu_edmonds(2, e, 4, 0, &r), DATAMUNGE_INVALID_ARGUMENT);
  const datamunge_algorithms_WeightedEdge big[] = {{0, 1, 1.5e308}, {0, 2, 1.5e308}};
  CHECK_STATUS(datamunge_algorithms_chu_liu_edmonds(3, big, 2, 0, &r), DATAMUNGE_OVERFLOW);
  CHECK_STR(datamunge_last_error(), "branching: total exceeds double range");

  datamunge_algorithms_WeightedEdge* c = NULL;
  CHECK_OK(datamunge_algorithms_rooted_cycle_edges(3, 1, 5, &c));
  CHECK(c[0].u == 0 && c[2].v == 3 && c[2].weight == 5 && c[3].u == 1 && c[3].v == 2 && c[5].v == 1);
  datamunge_free(c);
  CHECK_STATUS(datamunge_algorithms_rooted_cycle_edges(1, 1, 5, &c), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_algorithms_rooted_cycle_edges((size_t)-1, 1, 5, &c), DATAMUNGE_LENGTH_ERROR);
  datamunge_algorithms_BranchingTrace_free(NULL);
  return check_finish();
}
