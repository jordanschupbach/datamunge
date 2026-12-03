/** @file convex_hull_test.c
 *  @brief C tests for datamunge/geometry/convex_hull.h. */
#include "../check.h"

#include <datamunge/base/alloc.h>
#include <datamunge/geometry/convex_hull.h>

#include <math.h>

static datamunge_geometry_Point2D P(double x, double y) {
  datamunge_geometry_Point2D p;
  p.x = x;
  p.y = y;
  return p;
}

int main(void) {
  /* square with interior point, duplicate and collinear edge point */
  const datamunge_geometry_Point2D pts[7] = {P(2, 2), P(0, 0), P(1, 1), P(2, 0), P(0, 2), P(0, 0), P(1, 0)};
  datamunge_geometry_ConvexHullTrace t;
  CHECK_OK(datamunge_geometry_convex_hull_run(pts, 7, NULL, 0, &t));
  CHECK(t.hull_count == 4);
  CHECK(t.hull[0].x == 0 && t.hull[0].y == 0 && t.input_indices[0] == 1);
  CHECK(t.hull[1].x == 2 && t.hull[1].y == 0 && t.input_indices[1] == 3);
  CHECK(t.hull[2].x == 2 && t.hull[2].y == 2 && t.input_indices[2] == 0);
  CHECK(t.hull[3].x == 0 && t.hull[3].y == 2 && t.input_indices[3] == 4);
  CHECK(t.work.input_points == 7 && t.work.distinct_points == 6 && t.work.duplicate_comparisons == 6);
  CHECK(t.work.pushes == 12);
  CHECK(t.work.pops == 12 - (t.hull_count + 2));
  CHECK(t.events == NULL && t.lower == NULL && t.sorted_count == 6);
  datamunge_geometry_ConvexHullTrace_free(&t);
  CHECK(t.hull == NULL);
  datamunge_geometry_ConvexHullTrace_free(NULL);

  CHECK_OK(datamunge_geometry_convex_hull_run(pts, 7, NULL, 1, &t));
  CHECK(t.lower_count == 3 && t.upper_count == 3);
  CHECK(t.event_count > 0 && t.events[0].pass == DATAMUNGE_GEOMETRY_HULL_LOWER &&
        t.events[0].action == DATAMUNGE_GEOMETRY_HULL_PUSH && t.events[0].stack_size == 1);
  CHECK(t.events[t.event_count - 1].pass == DATAMUNGE_GEOMETRY_HULL_UPPER);
  /* sorted by (x, y, index) */
  for (size_t i = 1; i < t.sorted_count; ++i)
    CHECK(t.sorted[i - 1].point.x < t.sorted[i].point.x ||
          (t.sorted[i - 1].point.x == t.sorted[i].point.x && t.sorted[i - 1].point.y < t.sorted[i].point.y));
  datamunge_geometry_ConvexHullTrace_free(&t);

  /* degenerate inputs */
  CHECK_OK(datamunge_geometry_convex_hull_run(pts, 0, NULL, 1, &t));
  CHECK(t.hull_count == 0 && t.work.duplicate_comparisons == 0);
  datamunge_geometry_ConvexHullTrace_free(&t);
  const datamunge_geometry_Point2D same[3] = {P(1, 1), P(1, 1), P(1, 1)};
  CHECK_OK(datamunge_geometry_convex_hull_run(same, 3, NULL, 0, &t));
  CHECK(t.hull_count == 1 && t.input_indices[0] == 0);
  datamunge_geometry_ConvexHullTrace_free(&t);
  const datamunge_geometry_Point2D line[4] = {P(3, 0), P(0, 0), P(1, 0), P(2, 0)};
  CHECK_OK(datamunge_geometry_convex_hull_run(line, 4, NULL, 0, &t));
  CHECK(t.hull_count == 2 && t.input_indices[0] == 1 && t.input_indices[1] == 0);
  datamunge_geometry_ConvexHullTrace_free(&t);

  /* errors */
  datamunge_geometry_ConvexHullOptions o = datamunge_geometry_ConvexHullOptions_default();
  CHECK(o.max_points == 1000000 && o.max_events == 1000000);
  o.max_points = 6;
  CHECK_STATUS(datamunge_geometry_convex_hull_run(pts, 7, &o, 0, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "convex hull: complete point cap");
  o.max_points = 0;
  o.max_events = 3;
  CHECK_STATUS(datamunge_geometry_convex_hull_run(pts, 7, &o, 1, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "convex hull: actual event cap");
  CHECK(t.events == NULL && t.hull == NULL);
  CHECK_OK(datamunge_geometry_convex_hull_run(pts, 7, &o, 0, &t)); /* cap ignored without record */
  datamunge_geometry_ConvexHullTrace_free(&t);
  const datamunge_geometry_Point2D bad[2] = {P(0, 0), P(NAN, 1)};
  CHECK_STATUS(datamunge_geometry_convex_hull_run(bad, 2, NULL, 0, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "convex hull: nonfinite coordinate");

  /* Gaussian clouds: deterministic per seed */
  datamunge_geometry_Point2D *a = NULL, *b = NULL;
  CHECK_OK(datamunge_geometry_sample_gaussian_points(40, 20240728, 1000000, &a));
  CHECK_OK(datamunge_geometry_sample_gaussian_points(40, 20240728, 0, &b));
  int same_all = 1;
  double sum = 0;
  for (int i = 0; i < 40; ++i) {
    same_all &= a[i].x == b[i].x && a[i].y == b[i].y;
    sum += a[i].x + a[i].y;
  }
  CHECK(same_all);
  CHECK(fabs(sum / 80) < 0.5);
  datamunge_free(a);
  datamunge_free(b);
  CHECK_OK(datamunge_geometry_sample_gaussian_points(0, 1, 0, &a));
  CHECK(a == NULL);
  CHECK_STATUS(datamunge_geometry_sample_gaussian_points(4, 1, 3, &a), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "normal points: complete count cap");
  return check_finish();
}
