/** @file knn_graph_test.c
 *  @brief Graph geometry, ownership, random walks and spectrum through the C API. */

#include <datamunge/stats/knn_graph.h>

#include "../check.h"

/** @brief Checks connected components, strided operators and descending eigenvalues. */
static void test_components(void) {
  const double positions[] = {0, 0, 1, 0, 8, 0, 9, 0};
  datamunge_cvec_f64 points[4];
  for (size_t i = 0; i < 4; ++i) points[i] = (datamunge_cvec_f64){positions + 2 * i, 1, 2};
  datamunge_stats_KnnGraph graph = {0};
  CHECK_OK(datamunge_stats_KnnGraph_build(points, 4, 1, &graph));
  CHECK(graph.size == 4 && graph.row_start[4] == 4);
  size_t components = 0;
  CHECK_OK(datamunge_stats_KnnGraph_components(&graph, &components));
  CHECK(components == 2);
  datamunge_cvec_sz neighbors = {0};
  CHECK_OK(datamunge_stats_KnnGraph_neighbors(&graph, 2, &neighbors));
  CHECK(neighbors.size == 1 && neighbors.data[0] == 3);
  CHECK_STATUS(datamunge_stats_KnnGraph_neighbors(&graph, 4, &neighbors), DATAMUNGE_OUT_OF_RANGE);

  const double input[] = {2, 0, -4, 0, 8, 0, 7, 0};
  double output[] = {0, 100, 0, 100, 0, 100, 0, 100};
  const datamunge_cvec_f64 values = {input, 4, 2};
  const datamunge_vec_f64 result = {output, 4, 2};
  CHECK_OK(datamunge_stats_KnnGraph_adjacency_apply(&graph, values, result));
  CHECK(output[0] == -4 && output[2] == 2 && output[4] == 7 && output[6] == 8);
  CHECK(output[1] == 100 && output[7] == 100);
  CHECK_OK(datamunge_stats_KnnGraph_random_walk_spectrum(&graph, result));
  CHECK_NEAR(output[0], 1, 1e-12);
  CHECK_NEAR(output[2], 1, 1e-12);
  CHECK_NEAR(output[4], -1, 1e-12);
  CHECK_NEAR(output[6], -1, 1e-12);
  datamunge_stats_KnnGraph_clear(&graph);
  CHECK(!graph.size && !graph.row_start && !graph.neighbors && !graph.degree);
  datamunge_stats_KnnGraph_clear(&graph);
}

/** @brief Checks equal distances, asymmetric neighbour choices and invalid shapes. */
static void test_ties(void) {
  const double axis[] = {0, -1, 1};
  datamunge_cvec_f64 points[] = {{axis, 1, 1}, {axis + 1, 1, 1}, {axis + 2, 1, 1}};
  datamunge_stats_KnnGraph graph = {0};
  CHECK_OK(datamunge_stats_KnnGraph_build(points, 3, 1, &graph));
  datamunge_cvec_sz neighbors;
  CHECK_OK(datamunge_stats_KnnGraph_neighbors(&graph, 0, &neighbors));
  CHECK(neighbors.size == 2 && neighbors.data[0] == 1 && neighbors.data[1] == 2);
  CHECK(graph.row_start[3] == 4);
  const double input[] = {3, 1, 7};
  double output[3] = {0};
  CHECK_OK(datamunge_stats_KnnGraph_random_walk_apply(&graph, datamunge_cvec_f64_of(input, 3),
      datamunge_vec_f64_of(output, 3)));
  CHECK(output[0] == 4 && output[1] == 3 && output[2] == 3);
  CHECK_STATUS(datamunge_stats_KnnGraph_adjacency_apply(&graph, datamunge_cvec_f64_of(input, 2),
      datamunge_vec_f64_of(output, 3)), DATAMUNGE_INVALID_ARGUMENT);
  datamunge_stats_KnnGraph_clear(&graph);
  points[0].size = 0;
  CHECK_STATUS(datamunge_stats_KnnGraph_build(points, 3, 1, &graph), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "KnnGraph: all points must have the same dimension");
  CHECK_STATUS(datamunge_stats_KnnGraph_build(points, 3, 3, &graph), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "KnnGraph: need 1 <= k < number of points");
}

/** @brief Checks row-index tie-breaking even when all squared distances overflow. */
static void test_infinite_distances(void) {
  const double axis[] = {-1e200, 1e200, 0};
  const datamunge_cvec_f64 points[] = {{axis, 1, 1}, {axis + 1, 1, 1}, {axis + 2, 1, 1}};
  datamunge_stats_KnnGraph graph = {0};
  CHECK_OK(datamunge_stats_KnnGraph_build(points, 3, 1, &graph));
  datamunge_cvec_sz neighbors;
  CHECK_OK(datamunge_stats_KnnGraph_neighbors(&graph, 0, &neighbors));
  CHECK(neighbors.size == 3 && neighbors.data[0] == 0 && neighbors.data[2] == 2);
  datamunge_stats_KnnGraph_clear(&graph);
}

int main(void) {
  test_components();
  test_ties();
  test_infinite_distances();
  return check_finish();
}
