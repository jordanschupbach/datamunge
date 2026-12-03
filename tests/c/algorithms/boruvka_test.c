/* C tests for algorithms/boruvka.h. */
#include <datamunge/algorithms/boruvka.h>
#include <datamunge/base/alloc.h>

#include "../check.h"

int main(void) {
  const datamunge_algorithms_WeightedEdge e[] = {{0, 1, 4}, {0, 2, 1}, {1, 2, 2}, {1, 3, 5}, {2, 3, 8}, {3, 3, 0}};
  datamunge_algorithms_BoruvkaTrace t;
  CHECK_OK(datamunge_algorithms_boruvka_trace(4, e, 6, 0, &t));
  CHECK(t.forest.edge_count == 3 && t.forest.total_weight == 8 && t.forest.is_connected);
  CHECK(t.phases == NULL && t.phase_count == 0 && t.component_count == 1 && t.vertex_count == 4);
  datamunge_algorithms_BoruvkaTrace_free(&t);
  CHECK_OK(datamunge_algorithms_boruvka_trace(5, e, 6, 1, &t));
  CHECK(!t.forest.is_connected && t.component_count == 2 && t.phase_count == 2);
  CHECK(t.edge_scans == 12 && t.phases[0].components_before == 5 && t.phases[0].edges_scanned == 6);
  CHECK(t.phases[0].component_labels[4] == 4 && t.phases[0].choice_count == 4);
  CHECK(t.phases[1].accepted_count == 0 && t.phases[1].component_labels[3] == 0);
  datamunge_algorithms_BoruvkaTrace_free(&t);
  CHECK_OK(datamunge_algorithms_boruvka_trace(0, NULL, 0, 1, &t));
  CHECK(t.forest.is_connected && t.phase_count == 0);
  datamunge_algorithms_BoruvkaTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_boruvka_trace(3, e, 6, 1, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "boruvka: invalid edge");
  const datamunge_algorithms_WeightedEdge big[] = {{0, 1, 1.5e308}, {1, 2, 1.5e308}};
  CHECK_STATUS(datamunge_algorithms_boruvka_trace(3, big, 2, 1, &t), DATAMUNGE_OVERFLOW);
  datamunge_algorithms_WeightedEdge* d = NULL;
  CHECK_OK(datamunge_algorithms_dyadic_path_edges(9, &d));
  CHECK(d[0].weight == 1 && d[1].weight == 2 && d[3].weight == 3 && d[7].weight == 4 && d[7].u == 7);
  datamunge_free(d);
  CHECK_OK(datamunge_algorithms_dyadic_path_edges(1, &d));
  CHECK(d == NULL);
  CHECK_STATUS(datamunge_algorithms_dyadic_path_edges((size_t)-1, &d), DATAMUNGE_LENGTH_ERROR);
  datamunge_algorithms_BoruvkaTrace_free(NULL);
  return check_finish();
}
