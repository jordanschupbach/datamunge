/* C tests for algorithms/bellman_ford.h. */
#include <datamunge/algorithms/bellman_ford.h>
#include <datamunge/base/alloc.h>
#include <math.h>

#include "../check.h"

int main(void) {
  const datamunge_algorithms_WeightedEdge e[] = {{0, 1, 4}, {0, 2, 5}, {1, 2, -3}, {2, 3, 2}, {3, 1, 1}};
  datamunge_algorithms_BellmanFordResult r;
  CHECK_OK(datamunge_algorithms_bellman_ford(5, e, 5, 0, &r));
  CHECK(r.n == 5 && r.distance[0] == 0 && r.distance[1] == 4 && r.distance[2] == 1 && r.distance[3] == 3);
  CHECK(isinf(r.distance[4]) && r.predecessor[4] == DATAMUNGE_ALGORITHMS_NO_PREDECESSOR);
  CHECK(r.predecessor[2] == 1 && !r.has_negative_cycle && r.negative_cycle_size == 0);
  CHECK(r.passes >= 1 && r.relaxations_per_pass[r.passes - 1] == 0 && r.edge_checks == 5 * r.passes);
  size_t* path = NULL;
  size_t size = 0;
  CHECK_OK(datamunge_algorithms_bellman_ford_path_to(r.distance, r.predecessor, r.n, 3, &path, &size));
  CHECK(size == 4 && path[0] == 0 && path[1] == 1 && path[2] == 2 && path[3] == 3);
  datamunge_free(path);
  CHECK_OK(datamunge_algorithms_bellman_ford_path_to(r.distance, r.predecessor, r.n, 4, &path, &size));
  CHECK(size == 0 && path == NULL);
  CHECK_STATUS(datamunge_algorithms_bellman_ford_path_to(r.distance, r.predecessor, r.n, 5, &path, &size),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "shortest_path_to: target out of range");
  datamunge_algorithms_BellmanFordResult_free(&r);

  datamunge_algorithms_BellmanFordResult q;
  CHECK_OK(datamunge_algorithms_bellman_ford_queue(5, e, 5, 0, &q));
  CHECK(q.distance[3] == 3 && !q.has_negative_cycle);
  datamunge_algorithms_BellmanFordResult_free(&q);

  const datamunge_algorithms_WeightedEdge neg[] = {{0, 1, 1}, {1, 2, -1}, {2, 3, -1}, {3, 1, -1}};
  CHECK_OK(datamunge_algorithms_bellman_ford(4, neg, 4, 0, &r));
  CHECK(r.has_negative_cycle && r.negative_cycle_size == 3);
  datamunge_algorithms_BellmanFordResult_free(&r);
  CHECK_OK(datamunge_algorithms_bellman_ford_queue(4, neg, 4, 0, &q));
  CHECK(q.has_negative_cycle && q.negative_cycle_size == 3);
  datamunge_algorithms_BellmanFordResult_free(&q);

  CHECK_STATUS(datamunge_algorithms_bellman_ford(4, neg, 4, 4, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "bellman_ford: source vertex out of range");
  CHECK_STATUS(datamunge_algorithms_bellman_ford_queue(3, neg, 4, 0, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "bellman_ford_queue: edge endpoint out of range");
  datamunge_algorithms_BellmanFordResult_free(NULL);
  return check_finish();
}
