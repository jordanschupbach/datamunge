/* C tests for algorithms/dijkstra.h. */
#include <datamunge/algorithms/dijkstra.h>
#include <datamunge/base/alloc.h>
#include <math.h>

#include "../check.h"

int main(void) {
  const datamunge_algorithms_WeightedEdge e[] = {{0, 1, 4}, {0, 2, 1}, {2, 1, 2}, {1, 3, 1}, {2, 3, 5}};
  datamunge_algorithms_ShortestPathResult r;
  CHECK_OK(datamunge_algorithms_dijkstra(5, e, 5, 0, &r));
  CHECK(r.n == 5 && r.distance[1] == 3 && r.distance[2] == 1 && r.distance[3] == 4 && isinf(r.distance[4]));
  CHECK(r.predecessor[1] == 2 && r.predecessor[3] == 1 && r.predecessor[0] == DATAMUNGE_ALGORITHMS_NO_PREDECESSOR);
  size_t* path = NULL;
  size_t size = 0;
  CHECK_OK(datamunge_algorithms_dijkstra_reconstruct_path(r.distance, r.n, r.predecessor, r.n, 3, &path, &size));
  CHECK(size == 4 && path[0] == 0 && path[1] == 2 && path[2] == 1 && path[3] == 3);
  datamunge_free(path);
  CHECK_OK(datamunge_algorithms_dijkstra_reconstruct_path(r.distance, r.n, r.predecessor, r.n, 4, &path, &size));
  CHECK(size == 0 && !path);
  CHECK_STATUS(datamunge_algorithms_dijkstra_reconstruct_path(r.distance, r.n, r.predecessor, 4, 3, &path, &size),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "dijkstra path: mismatched vector sizes");
  datamunge_algorithms_ShortestPathResult_free(&r);

  datamunge_algorithms_DijkstraTrace t;
  CHECK_OK(datamunge_algorithms_dijkstra_trace(5, e, 5, 0, 0, &t));
  CHECK(t.work.input_edges == 5 && t.work.settled_vertices == 4 && t.work.edges_examined == 5);
  CHECK(t.work.heap_pushes == t.work.successful_relaxations + 1 && t.work.heap_pops == t.work.heap_pushes);
  CHECK(t.work.stale_pops == 2 && t.pop_count == t.work.heap_pops && t.relaxation_count == 5);
  CHECK(t.settled_count == 4 && t.settled_order[0] == 0 && t.settled_order[1] == 2 && t.settled_order[2] == 1);
  CHECK(t.predecessor_edge[1] == 2 && t.predecessor_edge[3] == 3);
  datamunge_algorithms_DijkstraTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_dijkstra_trace(5, e, 5, 0, 3, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "dijkstra: actual-event cap exceeded");

  const datamunge_algorithms_WeightedEdge bad[] = {{0, 1, -1}};
  CHECK_STATUS(datamunge_algorithms_dijkstra(2, bad, 1, 0, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "dijkstra: finite nonnegative weights required");
  CHECK_STATUS(datamunge_algorithms_dijkstra(2, e, 1, 2, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "dijkstra: source vertex out of range");
  const datamunge_algorithms_WeightedEdge big[] = {{0, 1, 1.5e308}, {1, 2, 1.5e308}};
  CHECK_STATUS(datamunge_algorithms_dijkstra(3, big, 2, 0, &r), DATAMUNGE_OVERFLOW);

  datamunge_algorithms_WeightedEdge* w = NULL;
  CHECK_OK(datamunge_algorithms_dijkstra_parallel_workload(3, 0, &w));
  CHECK(w && w[0].u == 0 && w[0].v == 1 && w[0].weight == 3 && w[2].weight == 1);
  datamunge_free(w);
  CHECK_STATUS(datamunge_algorithms_dijkstra_parallel_workload(4, 3, &w), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "dijkstra workload: complete edge/capacity limit");
  datamunge_algorithms_DijkstraTrace_free(NULL);
  datamunge_algorithms_ShortestPathResult_free(NULL);
  return check_finish();
}
