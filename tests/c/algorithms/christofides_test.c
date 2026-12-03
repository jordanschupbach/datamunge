/* C tests for datamunge/algorithms/christofides.h. */
#include <datamunge/algorithms/christofides.h>
#include <datamunge/base/alloc.h>

#include <math.h>
#include <stdint.h>

#include "../check.h"

int main(void) {
  /* Unit square: the optimal tour is the perimeter (cost 4). */
  const double pts[] = {0, 0, 1, 0, 1, 1, 0, 1};
  double d[16];
  CHECK_OK(datamunge_algorithms_euclidean_tsp_distances(pts, 4, d));
  CHECK(d[0] == 0 && d[1] == 1 && d[2] == sqrt(2.0) && d[8] == sqrt(2.0) && d[3] == 1);
  const double* rows[4] = {d, d + 4, d + 8, d + 12};
  const size_t widths[4] = {4, 4, 4, 4};
  bool metric = false;
  CHECK_OK(datamunge_algorithms_is_tsp_metric(rows, widths, 4, 0, &metric));
  CHECK(metric);
  datamunge_algorithms_ChristofidesOptions o = {22, 0};
  datamunge_algorithms_TourResult r;
  CHECK_OK(datamunge_algorithms_christofides_tsp(rows, widths, 4, 0, o, &r));
  CHECK(r.tour_size == 5 && r.tour[0] == 0 && r.tour[4] == 0 && r.cost == 4);
  datamunge_algorithms_TourResult_free(&r);
  CHECK(r.tour == NULL);

  datamunge_algorithms_ChristofidesTrace t;
  CHECK_OK(datamunge_algorithms_christofides_trace(rows, widths, 4, 0, o, &t));
  CHECK(t.tree_count == 3 && t.tree_cost == 3 && t.result.cost == 4);
  CHECK(t.odd_count == 2 && t.matching_count == 1 && t.matching_cost == 1);
  CHECK(t.euler_vertex_count == 5 && t.euler_edge_id_count == 4 && t.kept_position_count == 4);
  CHECK(t.euler_cost == 4 && t.work.input_entries == 16 && t.work.complete_edges == 6);
  CHECK(t.work.matching_table_entries == 4 && t.work.matching_masks == 1 && t.work.shortcut_vertices == 5);
  datamunge_algorithms_ChristofidesTrace_free(&t);

  CHECK_OK(datamunge_algorithms_christofides_tsp(NULL, NULL, 0, 7, o, &r));
  CHECK(r.tour_size == 0 && r.cost == 0);
  const double one = 0;
  const double* one_row[1] = {&one};
  const size_t one_width[1] = {1};
  CHECK_OK(datamunge_algorithms_christofides_tsp(one_row, one_width, 1, 0, o, &r));
  CHECK(r.tour_size == 2 && r.tour[0] == 0 && r.tour[1] == 0);
  datamunge_algorithms_TourResult_free(&r);

  CHECK_STATUS(datamunge_algorithms_christofides_tsp(rows, widths, 4, 4, o, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Christofides: start outside matrix");
  o.max_odd_vertices = 23;
  CHECK_STATUS(datamunge_algorithms_christofides_tsp(rows, widths, 4, 0, o, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Christofides: odd cap must be at most 22");
  o.max_odd_vertices = 1;
  CHECK_STATUS(datamunge_algorithms_christofides_tsp(rows, widths, 4, 0, o, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Christofides: odd vertices exceed exact matching cap");
  o.max_odd_vertices = 22;
  o.max_matching_states = 2;
  CHECK_STATUS(datamunge_algorithms_christofides_tsp(rows, widths, 4, 0, o, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Christofides: matching table cap exceeded");
  const size_t ragged[4] = {4, 3, 4, 4};
  CHECK_STATUS(datamunge_algorithms_is_tsp_metric(rows, ragged, 4, 0, &metric), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "TSP: distance matrix must be square");
  CHECK_STATUS(datamunge_algorithms_is_tsp_metric(rows, widths, 4, -1, &metric), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "TSP: invalid metric tolerance");
  d[1] = 3; /* breaks symmetry and the triangle inequality */
  CHECK_OK(datamunge_algorithms_is_tsp_metric(rows, widths, 4, 0, &metric));
  CHECK(!metric);
  d[1] = -1;
  CHECK_STATUS(datamunge_algorithms_christofides_tsp(rows, widths, 4, 0, o, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "TSP: invalid distance");
  const double bad_pts[] = {0, NAN};
  CHECK_STATUS(datamunge_algorithms_euclidean_tsp_distances(bad_pts, 1, d), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "TSP: nonfinite coordinate");

  double* hub = NULL;
  size_t hn = 0;
  CHECK_OK(datamunge_algorithms_hub_tsp_distances(3, 1, 1.5, &hub, &hn));
  CHECK(hn == 4 && hub[0] == 0 && hub[1] == 1 && hub[4] == 1 && hub[6] == 1.5 && hub[5] == 0);
  datamunge_free(hub);
  CHECK_STATUS(datamunge_algorithms_hub_tsp_distances(SIZE_MAX, 1, 1, &hub, &hn), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "TSP: hub vertex count overflow");
  CHECK_STATUS(datamunge_algorithms_hub_tsp_distances(2, -1, 1, &hub, &hn), DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
