/** @file delaunay_test.c
 *  @brief C tests for the exact-sign Delaunay triangulation. */
#include <datamunge/geometry/delaunay.h>
#include <datamunge/base/alloc.h>
#include "../check.h"

int main(void) {
  /* unit square plus centre and a duplicate of the centre (with -0.0 duplicate of the origin) */
  const datamunge_geometry_Point2D pts[] = {{0, 0}, {1, 0}, {1, 1}, {0, 1}, {0.5, 0.5}, {0.5, 0.5}, {-0.0, 0}};
  datamunge_geometry_DelaunayTrace t;
  CHECK_OK(datamunge_geometry_delaunay_run(pts, 7, true, 0, 0, 0, &t));
  CHECK(t.representative_count == 5 && t.input_count == 7 && t.point_count == 7);
  CHECK(t.representative_for_input[5] == 4 && t.representative_for_input[6] == 0);
  CHECK(t.has_seed && t.seed.a == 0 && t.seed.b == 1 && t.seed.c == 2);
  CHECK(t.triangle_count == 4);
  for (size_t k = 0; k < t.triangle_count; ++k) {
    CHECK(t.triangles[k].a < t.triangles[k].b && t.triangles[k].a < t.triangles[k].c);
    if (k) CHECK(t.triangles[k - 1].a <= t.triangles[k].a);
  }
  CHECK(t.step_count == 2 && t.work.insertions == 2);
  CHECK(t.steps[1].input_index == 4 && t.steps[1].removed_count >= 1);
  CHECK(t.steps[1].added_count == t.steps[1].boundary_count);

  datamunge_geometry_DelaunayAnalysis a;
  CHECK_OK(datamunge_geometry_delaunay_analyze(pts, 7, t.triangles, t.triangle_count, 0, &a));
  CHECK(a.distinct_points == 5 && a.used_points == 5 && a.triangles == 4 && a.edges == 8 && a.boundary_edges == 4);
  CHECK(a.circle_tests == 8 && a.interior_violations == 0);
  CHECK_NEAR(a.minimum_angle_degrees, 45.0, 1e-9);
  datamunge_geometry_Triangle dup[2] = {t.triangles[0], t.triangles[0]};
  CHECK_STATUS(datamunge_geometry_delaunay_analyze(pts, 7, dup, 2, 0, &a), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Delaunay analysis duplicate face");
  datamunge_geometry_DelaunayTrace_free(&t);
  CHECK(t.triangles == NULL);

  CHECK_OK(datamunge_geometry_delaunay_analyze(pts, 7, NULL, 0, 0, &a));
  CHECK(isnan(a.minimum_angle_degrees));
  CHECK_STATUS(datamunge_geometry_delaunay_run(pts, 7, false, 6, 0, 0, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Delaunay resource limit exceeded");
  const datamunge_geometry_Point2D line[] = {{0, 0}, {1, 1}, {2, 2}};
  CHECK_OK(datamunge_geometry_delaunay_run(line, 3, false, 0, 0, 0, &t));
  CHECK(!t.has_seed && t.triangle_count == 0 && t.work.seed_orientation_tests == 1);
  datamunge_geometry_DelaunayTrace_free(&t);
  const datamunge_geometry_Point2D bad[] = {{INFINITY, 0}};
  CHECK_STATUS(datamunge_geometry_delaunay_run(bad, 1, false, 0, 0, 0, &t), DATAMUNGE_INVALID_ARGUMENT);

  datamunge_geometry_Point2D* cloud = NULL;
  CHECK_OK(datamunge_geometry_delaunay_uniform_cloud(50, 20250728, 10, 0, &cloud));
  for (size_t i = 0; i < 50; ++i) CHECK(cloud[i].x >= 0 && cloud[i].x < 10 && cloud[i].y >= 0 && cloud[i].y < 10);
  CHECK_OK(datamunge_geometry_delaunay_run(cloud, 50, false, 0, 0, 0, &t));
  CHECK_OK(datamunge_geometry_delaunay_analyze(cloud, 50, t.triangles, t.triangle_count, 0, &a));
  CHECK(a.interior_violations == 0 && a.used_points == 50);
  datamunge_geometry_DelaunayTrace_free(&t);
  datamunge_free(cloud);
  CHECK_STATUS(datamunge_geometry_delaunay_uniform_cloud(5, 1, 0, 0, &cloud), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Delaunay cloud extent must be finite and positive");
  return check_finish();
}
