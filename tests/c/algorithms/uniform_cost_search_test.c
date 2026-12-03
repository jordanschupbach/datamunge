/** @file uniform_cost_search_test.c
 *  @brief The C uniform cost search: example graph distances, tie order, early exit and errors. */
#include <datamunge/algorithms/uniform_cost_search.h>
#include <math.h>
#include <stddef.h>

#include "../check.h"

int main(void) {
  /* Build the CSR adjacency of the undirected example. */
  size_t m = 0;
  const datamunge_algorithms_UniformCostExampleEdge* ex = datamunge_algorithms_uniform_cost_example_edges(&m);
  CHECK(m == 12);
  size_t offsets[11] = {0};
  datamunge_algorithms_UniformCostEdge edges[24];
  for (size_t i = 0; i < m; ++i) {
    ++offsets[ex[i].u + 1];
    ++offsets[ex[i].v + 1];
  }
  for (size_t u = 0; u < 10; ++u) offsets[u + 1] += offsets[u];
  size_t cursor[10];
  for (size_t u = 0; u < 10; ++u) cursor[u] = offsets[u];
  for (size_t i = 0; i < m; ++i) {
    edges[cursor[ex[i].u]].to = ex[i].v;
    edges[cursor[ex[i].u]++].weight = ex[i].weight;
    edges[cursor[ex[i].v]].to = ex[i].u;
    edges[cursor[ex[i].v]++].weight = ex[i].weight;
  }
  datamunge_algorithms_UniformCostResult r;
  CHECK_OK(datamunge_algorithms_uniform_cost_search(10, 10, offsets, edges, 0, 5, &r));
  /* 0 -> 2 -> 3 -> 5 costs 3 + 1 + 2 = 6 (0 -> 1 -> 3 is 4 = 0 -> 2 -> 3; first parent kept). */
  CHECK(r.found && r.cost == 6.0);
  CHECK(r.path_size == 4 && r.path[0] == 0 && r.path[3] == 5);
  CHECK(r.settled[0] == 0 && r.settled_costs[0] == 0.0 && r.settled[r.settled_size - 1] == 5);
  CHECK(r.expanded == (int)r.settled_size);
  datamunge_algorithms_UniformCostResult_free(&r);
  CHECK(r.path == NULL);

  /* Unreachable goal. */
  const size_t off2[] = {0, 0, 0};
  CHECK_OK(datamunge_algorithms_uniform_cost_search(2, 2, off2, NULL, 0, 1, &r));
  CHECK(!r.found && r.path_size == 0 && r.cost == 0.0 && r.expanded == 1);
  datamunge_algorithms_UniformCostResult_free(&r);
  datamunge_algorithms_UniformCostResult_free(NULL);

  /* Errors. */
  CHECK_STATUS(datamunge_algorithms_uniform_cost_search(2, 3, off2, NULL, 0, 1, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "UCS shape/endpoints");
  const size_t off1[] = {0, 1};
  datamunge_algorithms_UniformCostEdge neg = {0, -1.0};
  CHECK_STATUS(datamunge_algorithms_uniform_cost_search(1, 1, off1, &neg, 0, 0, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "UCS edge");
  const size_t offb[] = {0, 1, 2, 2};
  datamunge_algorithms_UniformCostEdge big[2] = {{1, 1.7e308}, {2, 1.7e308}};
  CHECK_STATUS(datamunge_algorithms_uniform_cost_search(3, 3, offb, big, 0, 2, &r), DATAMUNGE_OVERFLOW);
  CHECK_STR(datamunge_last_error(), "UCS cost overflow");
  return check_finish();
}
