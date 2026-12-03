/* C tests for datamunge/algorithms/bidirectional_search.h. */
#include <datamunge/algorithms/bidirectional_search.h>

#include <math.h>

#include "../check.h"

int main(void) {
  /* Path graph 0-1-2-3-4 plus a chord 0-4 in the directed copy only. */
  const size_t path[] = {0, 1, 1, 2, 2, 3, 3, 4};
  datamunge_algorithms_PairSearchResult r;
  CHECK_OK(datamunge_algorithms_bfs_pair_search(5, path, 4, 0, 4, false, &r));
  CHECK(r.found && r.distance == 4.0 && r.path_size == 5 && r.path[4] == 4 && r.meeting_vertex == 4);
  datamunge_algorithms_PairSearchResult_free(&r);
  CHECK_OK(datamunge_algorithms_bidirectional_bfs(5, path, 4, 0, 4, false, &r));
  CHECK(r.found && r.distance == 4.0 && r.path_size == 5 && r.path[0] == 0 && r.path[2] == 2);
  CHECK(r.forward_expanded == 4 && r.backward_expanded == 0); /* ties go forward */
  datamunge_algorithms_PairSearchResult_free(&r);
  CHECK_OK(datamunge_algorithms_bidirectional_bfs(5, path, 4, 4, 0, true, &r));
  CHECK(!r.found && isinf(r.distance) && r.path == NULL);
  datamunge_algorithms_PairSearchResult_free(&r);
  CHECK_OK(datamunge_algorithms_bidirectional_bfs(5, path, 4, 2, 2, false, &r));
  CHECK(r.found && r.path_size == 1 && r.distance == 0.0);
  datamunge_algorithms_PairSearchResult_free(&r);
  CHECK_STATUS(datamunge_algorithms_bfs_pair_search(5, path, 4, 0, 5, false, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "pair search: start or goal out of range");
  const size_t bad[] = {0, 7};
  CHECK_STATUS(datamunge_algorithms_bfs_pair_search(5, bad, 1, 0, 1, false, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "pair search: endpoint out of range");

  /* Weighted: the two-hop route 0->1->3 (2) beats the direct edge 0->3 (5). */
  const datamunge_algorithms_PairSearchEdge w[] = {{0, 1, 1.0}, {1, 3, 1.0}, {0, 3, 5.0}, {0, 2, 0.5}, {2, 3, 2.0}};
  CHECK_OK(datamunge_algorithms_dijkstra_pair_search(4, w, 5, 0, 3, &r));
  CHECK(r.found && r.distance == 2.0 && r.path_size == 3 && r.path[1] == 1);
  datamunge_algorithms_PairSearchResult_free(&r);
  CHECK_OK(datamunge_algorithms_bidirectional_dijkstra(4, w, 5, 0, 3, &r));
  CHECK(r.found && r.distance == 2.0 && r.path_size == 3 && r.path[1] == 1);
  datamunge_algorithms_PairSearchResult_free(&r);
  const datamunge_algorithms_PairSearchEdge neg[] = {{0, 1, -1.0}};
  CHECK_STATUS(datamunge_algorithms_bidirectional_dijkstra(2, neg, 1, 0, 1, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "pair search: weights must be non-negative");

  size_t counts[4];
  CHECK_OK(datamunge_algorithms_ball_sizes(5, path, 4, 2, 3, false, counts));
  CHECK(counts[0] == 1 && counts[1] == 3 && counts[2] == 5 && counts[3] == 5);
  return check_finish();
}
