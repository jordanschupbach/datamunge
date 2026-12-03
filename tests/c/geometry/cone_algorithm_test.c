/** @file cone_algorithm_test.c
 *  @brief C tests for datamunge/geometry/cone_algorithm.h. */
#include "../check.h"

#include <datamunge/base/alloc.h>
#include <datamunge/geometry/cone_algorithm.h>

int main(void) {
  /* 3x3 grid: the centre is interior (largest gap pi/2), corners are on the surface. */
  datamunge_geometry_Point2D g[9];
  for (int i = 0; i < 9; ++i) {
    g[i].x = i % 3;
    g[i].y = i / 3;
  }
  char* mask = NULL;
  CHECK_OK(datamunge_geometry_cone_surface_points(g, 9, 1.5, 2.0, &mask));
  CHECK(mask[4] == 0 && mask[0] == 1 && mask[1] == 1 && mask[8] == 1);
  datamunge_free(mask);

  datamunge_geometry_ConeSurfaceAnalysis a;
  CHECK_OK(datamunge_geometry_cone_surface_analyze(g, 9, 1.5, 2.0L, NULL, &a));
  CHECK(a.point_count == 9 && a.points[4].neighbors == 8);
  CHECK_NEAR((double)a.points[4].largest_gap, 3.141592653589793 / 4, 1e-15);
  CHECK(a.points[0].neighbors == 3 && a.points[0].surface);
  CHECK(a.work.pair_visits == 72 && a.work.validated_points == 9 && a.work.sort_calls == 9);
  CHECK(a.work.angle_evaluations == 40);
  datamunge_geometry_ConeSurfaceAnalysis_free(&a);
  CHECK(a.surface == NULL);
  datamunge_geometry_ConeSurfaceAnalysis_free(NULL);

  datamunge_geometry_ConeSurfaceTrace t;
  CHECK_OK(datamunge_geometry_cone_surface_trace(g, 9, 1.5, 2.0L, NULL, &t));
  CHECK(t.direction_offsets[9] == 40 && t.direction_offsets[5] - t.direction_offsets[4] == 8);
  {
    const datamunge_geometry_ConeDirection* d = t.directions + t.direction_offsets[4];
    for (int k = 1; k < 8; ++k) CHECK(d[k - 1].angle < d[k].angle);
  }
  datamunge_geometry_ConeSurfaceTrace_free(&t);
  CHECK(t.directions == NULL);
  datamunge_geometry_ConeSurfaceTrace_free(NULL);
  const datamunge_geometry_ConeSurfaceLimits few = {0, 5};
  CHECK_STATUS(datamunge_geometry_cone_surface_trace(g, 9, 1.5, 2.0L, &few, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "cone surface: actual direction-record cap");
  const datamunge_geometry_ConeSurfaceLimits pairs = {71, 0};
  CHECK_STATUS(datamunge_geometry_cone_surface_analyze(g, 9, 1.5, 2.0L, &pairs, &a), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "cone surface: complete pair-work cap");
  CHECK_STATUS(datamunge_geometry_cone_surface_analyze(g, 9, 0.0, 2.0L, NULL, &a), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "cone surface: require positive finite radius and angle in (0,2pi]");
  const datamunge_geometry_Point2D huge[2] = {{-1.7e308, 0}, {1.7e308, 0}};
  /* The widened difference 3.4e308 is finite in long double: both points are isolated. */
  CHECK_OK(datamunge_geometry_cone_surface_points(huge, 2, 1.0, 1.0, &mask));
  CHECK(mask[0] == 1 && mask[1] == 1);
  datamunge_free(mask);

  datamunge_geometry_Point2D* pts = NULL;
  size_t n = 0, n2 = 0;
  CHECK_OK(datamunge_geometry_sample_disk_candidates(1000, 2.0, 7, 1000000, &pts, &n));
  CHECK(n > 600 && n < 950);
  for (size_t i = 0; i < n; ++i) CHECK(pts[i].x * pts[i].x + pts[i].y * pts[i].y <= 4.0 + 1e-12);
  datamunge_geometry_Point2D* again = NULL;
  CHECK_OK(datamunge_geometry_sample_disk_candidates(1000, 2.0, 7, 1000000, &again, &n2));
  CHECK(n2 == n && again[0].x == pts[0].x);
  datamunge_free(pts);
  datamunge_free(again);
  CHECK_STATUS(datamunge_geometry_sample_disk_candidates(10, 2.0, 7, 5, &pts, &n), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "disk candidates: complete trial cap");
  CHECK_STATUS(datamunge_geometry_sample_disk_candidates(10, 1e308, 7, 50, &pts, &n), DATAMUNGE_INVALID_ARGUMENT);

  const char flags[9] = {1, 0, 1, 0, 1, 0, 1, 0, 1};
  const datamunge_geometry_Point2D c = {1, 1};
  datamunge_geometry_RadialFlagSummary r;
  CHECK_OK(datamunge_geometry_radial_flag_summary(g, 9, flags, 9, 0.5, 1.2, c, &r));
  CHECK(r.point_count == 9 && r.flagged_points == 5 && r.inner_points == 1 && r.inner_flagged == 1);
  CHECK(r.outer_points == 4 && r.outer_flagged == 4 && r.has_flagged);
  CHECK(r.min_flagged_radius == 0.0L);
  CHECK_NEAR((double)r.max_flagged_radius, 1.4142135623730951, 1e-15);
  const char bad[9] = {2, 0, 0, 0, 0, 0, 0, 0, 0};
  CHECK_STATUS(datamunge_geometry_radial_flag_summary(g, 9, bad, 9, 0.5, 1.2, c, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "radial flags: mask must contain only zero/one");
  CHECK_STATUS(datamunge_geometry_radial_flag_summary(g, 9, flags, 8, 0.5, 1.2, c, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "radial flags: invalid centre, cutoffs or mask length");
  return check_finish();
}
