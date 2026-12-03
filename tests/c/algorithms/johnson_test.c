/* C tests for algorithms/johnson.h. */
#include <datamunge/algorithms/johnson.h>
#include <math.h>

#include "../check.h"

int main(void) {
  const datamunge_algorithms_JohnsonOptions none = {0, 0, 0};
  const datamunge_algorithms_WeightedEdge e[] = {{0, 1, 3}, {1, 2, -2}, {0, 2, 4}, {2, 3, 1}};
  datamunge_algorithms_JohnsonAnalysis a;
  CHECK_OK(datamunge_algorithms_johnson_analyze(4, e, 4, none, &a));
  const double* d = a.result.distance;
  CHECK(a.result.n == 4 && !a.result.has_negative_cycle);
  CHECK(d[0 * 4 + 2] == 1 && d[0 * 4 + 3] == 2 && d[1 * 4 + 3] == -1 && isinf(d[3 * 4 + 0]) && d[2 * 4 + 2] == 0);
  CHECK(a.potentials[2] == -2 && a.reduced_count == 4);
  for (size_t i = 0; i < a.reduced_count; ++i) CHECK(a.reduced_weights[i] >= 0);
  CHECK(a.work.matrix_cells == 16 && a.work.reweighted_edges == 4 && a.work.restored_cells == 4 + 3 + 2 + 1);
  datamunge_algorithms_JohnsonAnalysis_free(&a);

  const datamunge_algorithms_WeightedEdge neg[] = {{0, 1, 1}, {1, 0, -2}};
  CHECK_OK(datamunge_algorithms_johnson_analyze(2, neg, 2, none, &a));
  CHECK(a.result.has_negative_cycle && isinf(a.result.distance[0]) && a.reduced_count == 0);
  datamunge_algorithms_JohnsonAnalysis_free(&a);

  datamunge_algorithms_JohnsonTrace t;
  const datamunge_algorithms_JohnsonOptions o = {1000000, 1000000, 1000000};
  CHECK_OK(datamunge_algorithms_johnson_trace(4, e, 4, o, &t));
  CHECK(t.vertex_count == 4 && t.edge_count == 4 && t.edges[1].weight == -2);
  CHECK(t.event_count > 0 && t.events[0].action == DATAMUNGE_ALGORITHMS_JOHNSON_POTENTIAL);
  CHECK(t.events[t.event_count - 1].action == DATAMUNGE_ALGORITHMS_JOHNSON_RESTORE);
  datamunge_algorithms_JohnsonTrace_free(&t);
  const datamunge_algorithms_JohnsonOptions few = {0, 0, 5};
  CHECK_STATUS(datamunge_algorithms_johnson_trace(4, e, 4, few, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Johnson actual event ceiling");
  const datamunge_algorithms_JohnsonOptions cells = {0, 15, 0};
  CHECK_STATUS(datamunge_algorithms_johnson_analyze(4, e, 4, cells, &a), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Johnson complete admission");
  const datamunge_algorithms_WeightedEdge bad[] = {{0, 4, 1}};
  CHECK_STATUS(datamunge_algorithms_johnson_analyze(4, bad, 1, none, &a), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Johnson invalid edge");
  CHECK_OK(datamunge_algorithms_johnson_analyze(0, NULL, 0, none, &a));
  CHECK(a.result.n == 0 && a.result.distance == NULL);
  datamunge_algorithms_JohnsonAnalysis_free(&a);
  datamunge_algorithms_JohnsonTrace_free(NULL);
  datamunge_algorithms_JohnsonAnalysis_free(NULL);
  return check_finish();
}
