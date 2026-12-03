/** @file proximity_graph_search_test.c
 *  @brief C tests for datamunge/geometry/proximity_graph_search.h. */
#include <datamunge/geometry/proximity_graph_search.h>

#include "../check.h"

int main(void) {
  /* Five points on a line, a path graph 0-1-2-3-4. */
  const double c[5][1] = {{0}, {1}, {2}, {3}, {4}};
  const double* points[5] = {c[0], c[1], c[2], c[3], c[4]};
  const size_t psz[5] = {1, 1, 1, 1, 1};
  const size_t a0[] = {1}, a1[] = {0, 2}, a2[] = {1, 3}, a3[] = {2, 4}, a4[] = {3};
  const size_t* adj[5] = {a0, a1, a2, a3, a4};
  const size_t asz[5] = {1, 2, 2, 2, 1};
  const double q[1] = {3.2};
  datamunge_geometry_GraphSearchResult r;
  CHECK_OK(datamunge_geometry_proximity_graph_search(points, psz, 5, adj, asz, 5, q, 1, 0, 2, 4, &r));
  CHECK(r.count == 2);
  CHECK(r.indices[0] == 3 && r.indices[1] == 4);
  CHECK_NEAR(r.distances[0], 0.2, 1e-12);
  CHECK_NEAR(r.distances[1], 0.8, 1e-12);
  CHECK(r.evaluations == 5);
  datamunge_geometry_GraphSearchResult_free(&r);
  CHECK(r.indices == NULL && r.count == 0);

  /* Greedy routing (ef = k = 1) still walks the path to the minimum. */
  CHECK_OK(datamunge_geometry_proximity_graph_search(points, psz, 5, adj, asz, 5, q, 1, 0, 1, 1, &r));
  CHECK(r.count == 1 && r.indices[0] == 3);
  datamunge_geometry_GraphSearchResult_free(&r);
  datamunge_geometry_GraphSearchResult_free(NULL);

  CHECK_STATUS(datamunge_geometry_proximity_graph_search(points, psz, 5, adj, asz, 4, q, 1, 0, 1, 1, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "proximity_graph_search: one neighbour list per point");
  CHECK_STATUS(datamunge_geometry_proximity_graph_search(points, psz, 5, adj, asz, 5, q, 1, 5, 1, 1, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "proximity_graph_search: entry out of range");
  CHECK_STATUS(datamunge_geometry_proximity_graph_search(points, psz, 5, adj, asz, 5, q, 1, 0, 0, 1, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "proximity_graph_search: k must be at least 1");
  CHECK_STATUS(datamunge_geometry_proximity_graph_search(points, psz, 5, adj, asz, 5, q, 2, 0, 1, 1, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "proximity_graph_search: the query has the wrong dimension");
  const size_t bad[] = {7};
  const size_t* adj_bad[5] = {bad, a1, a2, a3, a4};
  CHECK_STATUS(datamunge_geometry_proximity_graph_search(points, psz, 5, adj_bad, asz, 5, q, 1, 0, 1, 1, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "proximity_graph_search: neighbour index out of range");
  return check_finish();
}
