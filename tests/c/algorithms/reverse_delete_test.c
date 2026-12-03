/** @file reverse_delete_test.c
 *  @brief C tests for datamunge/algorithms/reverse_delete.h. */
#include "../check.h"

#include <datamunge/algorithms/reverse_delete.h>
#include <datamunge/base/alloc.h>

int main(void) {
  datamunge_algorithms_WeightedEdge tri[3] = {{0, 1, 1.0}, {1, 2, 2.0}, {0, 2, 8.0}};
  datamunge_algorithms_ReverseDeleteRun r;
  CHECK_OK(datamunge_algorithms_reverse_delete_run(3, tri, 3, NULL, 0, &r));
  CHECK(r.forest.edge_count == 2);
  CHECK(r.forest.total_weight == 3.0);
  CHECK(r.forest.is_connected);
  CHECK(r.order[0] == 2 && r.order[1] == 1 && r.order[2] == 0);
  CHECK(r.kept[0] == 1 && r.kept[1] == 1 && r.kept[2] == 0);
  CHECK(r.initial_components == 1);
  CHECK(r.connectivity_passes == 4);
  CHECK(r.edge_visits == 12);
  CHECK(r.step_count == 0 && r.steps == NULL);
  datamunge_algorithms_ReverseDeleteRun_free(&r);
  CHECK(r.order == NULL);
  datamunge_algorithms_ReverseDeleteRun_free(NULL);

  CHECK_OK(datamunge_algorithms_reverse_delete_run(3, tri, 3, NULL, 1, &r));
  CHECK(r.step_count == 3);
  CHECK(r.steps[0].edge_index == 2 && r.steps[0].removed && r.steps[0].components_without == 1);
  CHECK(r.steps[0].kept[2] == 0 && r.steps[0].kept[0] == 1);
  CHECK(!r.steps[1].removed && r.steps[1].components_without == 2);
  datamunge_algorithms_ReverseDeleteRun_free(&r);

  /* Disconnected graph with a self-loop and a parallel edge. */
  datamunge_algorithms_WeightedEdge g[4] = {{0, 0, 5.0}, {0, 1, 2.0}, {1, 0, 2.0}, {2, 3, -1.0}};
  CHECK_OK(datamunge_algorithms_reverse_delete_run(5, g, 4, NULL, 0, &r));
  CHECK(r.initial_components == 3);
  CHECK(!r.forest.is_connected);
  CHECK(r.forest.edge_count == 2);
  CHECK(r.forest.total_weight == 1.0);
  CHECK(r.kept[0] == 0 && r.kept[1] == 0 && r.kept[2] == 1 && r.kept[3] == 1);
  datamunge_algorithms_ReverseDeleteRun_free(&r);

  CHECK_OK(datamunge_algorithms_reverse_delete_run(0, NULL, 0, NULL, 0, &r));
  CHECK(r.forest.is_connected && r.forest.edge_count == 0 && r.connectivity_passes == 1);
  datamunge_algorithms_ReverseDeleteRun_free(&r);

  datamunge_algorithms_WeightedEdge bad[1] = {{0, 3, 1.0}};
  CHECK_STATUS(datamunge_algorithms_reverse_delete_run(3, bad, 1, NULL, 0, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "reverse delete: invalid edge");
  bad[0].v = 1;
  bad[0].weight = NAN;
  CHECK_STATUS(datamunge_algorithms_reverse_delete_run(3, bad, 1, NULL, 0, &r), DATAMUNGE_INVALID_ARGUMENT);
  datamunge_algorithms_ReverseDeleteOptions o = datamunge_algorithms_ReverseDeleteOptions_default();
  CHECK(o.max_edge_visits == 10000000);
  o.max_vertices = 2;
  CHECK_STATUS(datamunge_algorithms_reverse_delete_run(3, tri, 3, &o, 0, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "reverse delete: input policy");
  o = datamunge_algorithms_ReverseDeleteOptions_default();
  o.max_edge_visits = 5;
  CHECK_STATUS(datamunge_algorithms_reverse_delete_run(3, tri, 3, &o, 0, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "reverse delete: work policy");
  CHECK(r.order == NULL);
  o = datamunge_algorithms_ReverseDeleteOptions_default();
  o.max_trace_entries = 7;
  CHECK_STATUS(datamunge_algorithms_reverse_delete_run(3, tri, 3, &o, 1, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "reverse delete: history policy");
  datamunge_algorithms_WeightedEdge big[2] = {{0, 1, 1e308}, {1, 2, 1e308}};
  CHECK_STATUS(datamunge_algorithms_reverse_delete_run(3, big, 2, NULL, 0, &r), DATAMUNGE_OVERFLOW);
  CHECK_STR(datamunge_last_error(), "reverse delete: total weight");

  datamunge_algorithms_WeightedEdge* cyc = NULL;
  CHECK_OK(datamunge_algorithms_reverse_delete_cycle(4, &cyc));
  CHECK(cyc[3].u == 3 && cyc[3].v == 0 && cyc[3].weight == 4.0 && cyc[0].weight == 1.0);
  CHECK_OK(datamunge_algorithms_reverse_delete_run(4, cyc, 4, NULL, 0, &r));
  CHECK(r.forest.total_weight == 6.0 && r.kept[3] == 0);
  datamunge_algorithms_ReverseDeleteRun_free(&r);
  datamunge_free(cyc);
  CHECK_STATUS(datamunge_algorithms_reverse_delete_cycle(2, &cyc), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "reverse delete cycle: need three vertices");
  CHECK_STATUS(datamunge_algorithms_reverse_delete_cycle(100001, &cyc), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "reverse delete cycle: vertex policy");
  return check_finish();
}
