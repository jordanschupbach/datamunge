/** @file floyd_warshall_test.c
 *  @brief C tests for datamunge/algorithms/floyd_warshall.h. */
#include <datamunge/algorithms/floyd_warshall.h>
#include <datamunge/base/alloc.h>
#include <math.h>

#include "../check.h"

int main(void) {
  datamunge_algorithms_FloydWarshallEdge e[DATAMUNGE_ALGORITHMS_FLOYD_WARSHALL_EXAMPLE_EDGES];
  datamunge_algorithms_floyd_warshall_example_edges(e);
  datamunge_algorithms_AllPairsShortestPaths r;
  datamunge_algorithms_FloydWarshallWork w;
  CHECK_OK(datamunge_algorithms_floyd_warshall_work(5, e, 9, &r, &w));
  /* CLRS figure 25.4 final distance matrix. */
  const double expected[25] = {0, 1, -3, 2, -4, 3, 0, -4, 1, -1, 7, 4, 0, 5, 3, 2, -1, -5, 0, -2, 8, 5, 1, 6, 0};
  int same = 1;
  for (int i = 0; i < 25; ++i) same &= r.distance[i] == expected[i];
  CHECK(same && !r.has_negative_cycle && w.seed_improvements == 9 && w.diagonal_checks == 5);

  const double* drows[5];
  const size_t* nrows[5];
  size_t widths[5];
  for (int i = 0; i < 5; ++i) {
    drows[i] = r.distance + 5 * i;
    nrows[i] = r.next + 5 * i;
    widths[i] = 5;
  }
  datamunge_algorithms_FloydWarshallMatrices m = {drows, widths, 5, nrows, widths, 5};
  size_t* path = NULL;
  size_t count = 0;
  CHECK_OK(datamunge_algorithms_reconstruct_path(m, 0, 2, &path, &count)); /* 0 -> 4 -> 3 -> 2 */
  CHECK(count == 4 && path[0] == 0 && path[1] == 4 && path[2] == 3 && path[3] == 2);
  datamunge_free(path);
  datamunge_algorithms_FloydWarshallPairStatus s;
  CHECK_OK(datamunge_algorithms_floyd_warshall_pair_status(m, 1, 0, &s));
  CHECK(s == DATAMUNGE_ALGORITHMS_FLOYD_WARSHALL_FINITE);
  CHECK_STATUS(datamunge_algorithms_floyd_warshall_pair_status(m, 5, 0, &s), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Floyd-Warshall: query endpoint out of range");
  datamunge_algorithms_AllPairsShortestPaths_free(&r);

  /* Negative cycle 0 <-> 1, vertex 2 only reachable from it, vertex 3 isolated. */
  const datamunge_algorithms_FloydWarshallEdge neg[3] = {{0, 1, 1}, {1, 0, -2}, {1, 2, 1}};
  CHECK_OK(datamunge_algorithms_floyd_warshall_work(4, neg, 3, &r, NULL));
  CHECK(r.has_negative_cycle);
  for (int i = 0; i < 4; ++i) {
    drows[i] = r.distance + 4 * i;
    nrows[i] = r.next + 4 * i;
    widths[i] = 4;
  }
  m.distance_rows = m.next_rows = 4;
  CHECK_OK(datamunge_algorithms_floyd_warshall_pair_status(m, 0, 2, &s));
  CHECK(s == DATAMUNGE_ALGORITHMS_FLOYD_WARSHALL_UNBOUNDED);
  CHECK_OK(datamunge_algorithms_floyd_warshall_pair_status(m, 3, 0, &s));
  CHECK(s == DATAMUNGE_ALGORITHMS_FLOYD_WARSHALL_UNREACHABLE);
  CHECK_STATUS(datamunge_algorithms_reconstruct_path(m, 0, 2, &path, &count), DATAMUNGE_DOMAIN_ERROR);
  uint8_t* mask = NULL;
  size_t n = 0;
  CHECK_OK(datamunge_algorithms_floyd_warshall_unbounded_pairs(m, &mask, &n));
  CHECK(n == 4 && mask[0 * 4 + 2] && !mask[3 * 4 + 3] && !mask[2 * 4 + 0]);
  datamunge_free(mask);
  widths[2] = 3;
  CHECK_STATUS(datamunge_algorithms_floyd_warshall_unbounded_pairs(m, &mask, &n), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "reconstruct_path: distance matrix not square");
  datamunge_algorithms_AllPairsShortestPaths_free(&r);

  datamunge_algorithms_FloydWarshallTrace t;
  CHECK_OK(datamunge_algorithms_floyd_warshall_trace(5, e, 9, 0, &t));
  CHECK(t.stage_count == 6 && t.relaxation_count == t.work.relaxations && t.edge_count == 9);
  CHECK(t.stage_distance[0 * 25 + 4] == -4 && isinf(t.stage_distance[0 * 25 + 3]));
  datamunge_algorithms_FloydWarshallTrace_free(&t);
  size_t bound = 0;
  CHECK_OK(datamunge_algorithms_floyd_warshall_trace_entries(5, 9, &bound));
  CHECK(bound == 9 + 60 + 6 * 61 + 125);
  CHECK_STATUS(datamunge_algorithms_floyd_warshall_trace(5, e, 9, 100, &t), DATAMUNGE_LENGTH_ERROR);
  const datamunge_algorithms_FloydWarshallEdge badv[1] = {{0, 5, 1}};
  CHECK_STATUS(datamunge_algorithms_floyd_warshall_work(5, badv, 1, &r, NULL), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "floyd_warshall: edge endpoint out of range");
  return check_finish();
}
