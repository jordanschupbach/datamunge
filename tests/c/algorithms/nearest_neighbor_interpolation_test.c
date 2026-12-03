/** @file nearest_neighbor_interpolation_test.c
 *  @brief C tests for nearest-sample interpolation. */
#include <datamunge/algorithms/nearest_neighbor_interpolation.h>

#include "../check.h"

int main(void) {
  const double xs[4] = {0, 1, 2, 4}, ys[4] = {10, 11, 12, 14};
  double v;
  CHECK_OK(datamunge_algorithms_nearest_neighbor_validate(xs, 4, ys, 4, 0));
  CHECK_OK(datamunge_algorithms_nearest_neighbor_evaluate(xs, ys, 4, 0.4, &v));
  CHECK(v == 10);
  CHECK_OK(datamunge_algorithms_nearest_neighbor_evaluate(xs, ys, 4, 0.5, &v));
  CHECK(v == 10); /* ties choose the lower sample */
  CHECK_OK(datamunge_algorithms_nearest_neighbor_evaluate(xs, ys, 4, 3.1, &v));
  CHECK(v == 14);
  CHECK_OK(datamunge_algorithms_nearest_neighbor_evaluate(xs, ys, 4, -7, &v));
  CHECK(v == 10);
  CHECK_OK(datamunge_algorithms_nearest_neighbor_evaluate(xs, ys, 0, 1, &v));
  CHECK(v == 0);
  datamunge_algorithms_NearestNeighborTrace t;
  CHECK_OK(datamunge_algorithms_nearest_neighbor_trace(xs, ys, 4, 2.9, 0, &t));
  CHECK(t.route == 3 && t.selected == 2 && t.endpoint_tests == 2 && t.step_count == 2);
  CHECK(t.captured_entries == 10 + 2);
  CHECK_NEAR((double)t.left_distance, 0.9, 1e-15);
  CHECK_STATUS(datamunge_algorithms_nearest_neighbor_trace(xs, ys, 4, 2.9, 11, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "nearest neighbor: search capture quota exceeded");
  CHECK_STATUS(datamunge_algorithms_nearest_neighbor_trace(xs, ys, 4, 2.9, 9, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "nearest neighbor: capture quota exceeded");
  CHECK_STATUS(datamunge_algorithms_nearest_neighbor_evaluate(xs, ys, 4, INFINITY, &v), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_algorithms_nearest_neighbor_validate(xs, 4, ys, 3, 0), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "nearest neighbor: node shapes differ");
  CHECK_STATUS(datamunge_algorithms_nearest_neighbor_validate(xs, 4, ys, 4, 3), DATAMUNGE_LENGTH_ERROR);
  double dx[9], dy[9];
  datamunge_algorithms_nearest_neighbor_demo(dx, dy);
  CHECK(dx[8] == 8 * .8 && dy[0] == 0);
  double sx[9], sy[9], q[11], tr[11], va[11], er[11], mx, ref;
  CHECK_OK(datamunge_algorithms_nearest_neighbor_demo_study(9, 10, sx, sy, q, tr, va, er, &mx, &ref));
  CHECK(q[10] == 6.4 && mx >= 0 && mx <= ref * 1.01 + 1e-12);
  CHECK_STATUS(datamunge_algorithms_nearest_neighbor_demo_study_check(1, 10), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_algorithms_nearest_neighbor_demo_study_check(2, 1000001), DATAMUNGE_LENGTH_ERROR);
  return check_finish();
}
