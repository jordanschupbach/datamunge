/** @file dag_longest_path_test.c
 *  @brief C tests for DAG longest paths (datamunge/algorithms/dag_longest_path.h). */
#include <datamunge/algorithms/dag_longest_path.h>

#include <datamunge/base/alloc.h>

#include "../check.h"

int main(void) {
  /* 0->1 (3), 0->2 (2), 2->1 (4), 1->3 (1); vertex 4 isolated. */
  const datamunge_algorithms_WeightedEdge e[4] = {{0, 1, 3}, {0, 2, 2}, {2, 1, 4}, {1, 3, 1}};
  datamunge_algorithms_LongestPathResult r;
  CHECK_OK(datamunge_algorithms_dag_longest_paths(5, e, 4, 0, &r));
  CHECK(r.n == 5);
  CHECK(r.distance[1] == 6 && r.distance[3] == 7 && r.distance[4] == -INFINITY);
  CHECK(r.predecessor[1] == 2 && r.predecessor[0] == 5 && r.predecessor[4] == 5);
  datamunge_algorithms_LongestPathResult_free(&r);
  datamunge_algorithms_LongestPathResult_free(NULL);

  datamunge_algorithms_DagLongestPathTrace t;
  CHECK_OK(datamunge_algorithms_dag_longest_paths_trace(5, e, 4, 0, 0, 0, &t));
  CHECK(t.work.topological_pops == 5 && t.work.topological_edge_visits == 4);
  CHECK(t.work.reachable_vertices == 4 && t.relaxation_count == 4 && t.work.improvements == 4);
  CHECK(t.predecessor_edge[1] == 2 && t.predecessor_edge[4] == 4);
  datamunge_algorithms_DagPath p;
  CHECK_OK(datamunge_algorithms_dag_longest_path_to(t.source, t.edges, t.edge_count, t.result.distance, 5,
                                                   t.result.predecessor, 5, t.predecessor_edge, 5, 3, &p));
  CHECK(p.found && p.vertex_count == 4 && p.edge_count == 3);
  CHECK(p.vertices[0] == 0 && p.vertices[1] == 2 && p.vertices[2] == 1 && p.vertices[3] == 3);
  CHECK(p.edge_indices[0] == 1 && p.edge_indices[2] == 3 && p.weight == 7);
  datamunge_algorithms_DagPath_free(&p);
  CHECK_OK(datamunge_algorithms_dag_longest_path_to(t.source, t.edges, t.edge_count, t.result.distance, 5,
                                                   t.result.predecessor, 5, t.predecessor_edge, 5, 4, &p));
  CHECK(!p.found && p.vertex_count == 0 && p.weight == -INFINITY);
  CHECK_STATUS(datamunge_algorithms_dag_longest_path_to(t.source, t.edges, t.edge_count, t.result.distance, 5,
                                                       t.result.predecessor, 5, t.predecessor_edge, 5, 5, &p),
               DATAMUNGE_OUT_OF_RANGE);
  CHECK_STR(datamunge_last_error(), "DAG path: target out of range");
  CHECK_STATUS(datamunge_algorithms_dag_longest_path_to(t.source, t.edges, t.edge_count, t.result.distance, 5,
                                                       t.result.predecessor, 4, t.predecessor_edge, 5, 1, &p),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "DAG path: malformed result/source");
  t.result.distance[3] = 8;
  CHECK_STATUS(datamunge_algorithms_dag_longest_path_to(t.source, t.edges, t.edge_count, t.result.distance, 5,
                                                       t.result.predecessor, 5, t.predecessor_edge, 5, 3, &p),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "DAG path: inconsistent distance recurrence");
  datamunge_algorithms_DagLongestPathTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_dag_longest_paths_trace(5, e, 4, 0, 4, 0, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "DAG longest paths: complete input cap exceeded");

  const datamunge_algorithms_WeightedEdge cyc[2] = {{0, 1, 1}, {1, 0, 1}};
  CHECK_STATUS(datamunge_algorithms_dag_longest_paths(2, cyc, 2, 0, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "DAG longest paths: graph contains a cycle");
  CHECK_STATUS(datamunge_algorithms_dag_longest_paths(2, cyc, 2, 2, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "DAG longest paths: source out of range");
  const datamunge_algorithms_WeightedEdge big[2] = {{0, 1, 1e308}, {1, 2, 1e308}};
  CHECK_STATUS(datamunge_algorithms_dag_longest_paths(3, big, 2, 0, &r), DATAMUNGE_OVERFLOW);
  CHECK_STR(datamunge_last_error(), "DAG longest paths: nonfinite reachable candidate");

  datamunge_algorithms_WeightedEdge* band = NULL;
  size_t count = 0;
  CHECK_OK(datamunge_algorithms_dag_forward_band_edges(5, 2, 1.5, 0, &band, &count));
  CHECK(count == 7); /* 4 + 3 */
  CHECK(band[0].u == 0 && band[0].v == 1 && band[1].v == 2 && band[6].u == 3 && band[6].v == 4 && band[6].weight == 1.5);
  datamunge_free(band);
  CHECK_OK(datamunge_algorithms_dag_forward_band_edges(5, 100, 1.0, 0, &band, &count));
  CHECK(count == 10);
  datamunge_free(band);
  CHECK_STATUS(datamunge_algorithms_dag_forward_band_edges(5, 2, 1.0, 6, &band, &count), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "DAG band: complete edge cap exceeded");
  CHECK_STATUS(datamunge_algorithms_dag_forward_band_edges(0, 0, NAN, 0, &band, &count), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "DAG band: nonfinite weight");
  return check_finish();
}
