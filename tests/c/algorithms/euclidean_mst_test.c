/** @file euclidean_mst_test.c
 *  @brief C tests for the Euclidean MST (datamunge/algorithms/euclidean_mst.h). */
#include <datamunge/algorithms/euclidean_mst.h>

#include <stdint.h>

#include "../check.h"

int main(void) {
  size_t pairs = 99;
  CHECK_OK(datamunge_algorithms_euclidean_mst_pair_count(0, &pairs));
  CHECK(pairs == 0);
  CHECK_OK(datamunge_algorithms_euclidean_mst_pair_count(5, &pairs));
  CHECK(pairs == 10);
  CHECK_STATUS(datamunge_algorithms_euclidean_mst_pair_count(SIZE_MAX, &pairs), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Euclidean MST vertex container geometry exceeded");
  CHECK_STATUS(datamunge_algorithms_euclidean_mst_pair_count((size_t)1 << 32, &pairs), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Euclidean MST edge container geometry exceeded");

  /* Unit square plus centre: four spokes of length sqrt(2)/2. */
  const datamunge_algorithms_Point2D sq[5] = {{0, 0}, {1, 0}, {0, 1}, {1, 1}, {0.5, 0.5}};
  datamunge_algorithms_EuclideanMstOutcome o;
  CHECK_OK(datamunge_algorithms_euclidean_minimum_spanning_tree_work(sq, 5, &o));
  CHECK(o.result.edge_count == 4 && o.result.is_connected);
  CHECK_NEAR(o.result.total_weight, 2.0 * sqrt(2.0), 1e-12);
  CHECK(o.work.distance_evaluations == 10 && o.work.kruskal.accepted_edges == 4);
  datamunge_algorithms_EuclideanMstOutcome_free(&o);
  datamunge_algorithms_EuclideanMstOutcome_free(NULL);

  CHECK_OK(datamunge_algorithms_euclidean_minimum_spanning_tree_work(NULL, 0, &o));
  CHECK(o.result.edge_count == 0 && o.result.is_connected);
  datamunge_algorithms_EuclideanMstOutcome_free(&o);

  datamunge_algorithms_EuclideanMstTrace t;
  CHECK_OK(datamunge_algorithms_euclidean_minimum_spanning_tree_trace(sq, 5, 0, &t));
  CHECK(t.point_count == 5 && t.kruskal.input_count == 10 && t.distance_evaluations == 10);
  CHECK(t.captured_entries == 5 + t.kruskal.captured_entries);
  CHECK(t.points[4].x == 0.5);
  datamunge_algorithms_EuclideanMstTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_euclidean_minimum_spanning_tree_trace(sq, 5, 14, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Euclidean MST initial capture limit exceeded");

  const datamunge_algorithms_Point2D bad[2] = {{0, 0}, {NAN, 1}};
  CHECK_STATUS(datamunge_algorithms_euclidean_minimum_spanning_tree_work(bad, 2, &o), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Euclidean MST requires finite coordinates");
  const datamunge_algorithms_Point2D far[2] = {{-1.7e308, 0}, {1.7e308, 0}};
  CHECK_STATUS(datamunge_algorithms_euclidean_minimum_spanning_tree_work(far, 2, &o), DATAMUNGE_OVERFLOW);
  CHECK_STR(datamunge_last_error(), "Euclidean MST coordinate difference overflow");
  const datamunge_algorithms_Point2D diag[2] = {{0, 0}, {1.5e308, 1.5e308}};
  CHECK_STATUS(datamunge_algorithms_euclidean_minimum_spanning_tree_work(diag, 2, &o), DATAMUNGE_OVERFLOW);
  CHECK_STR(datamunge_last_error(), "Euclidean MST distance overflow");
  return check_finish();
}
