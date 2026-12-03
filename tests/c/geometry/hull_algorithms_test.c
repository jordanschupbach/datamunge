/** @file hull_algorithms_test.c
 *  @brief C tests for geometry/hull_algorithms.h: tangents, Chan's algorithm, layers and clouds. */
#include "../check.h"

#include <datamunge/base/alloc.h>
#include <datamunge/geometry/hull_algorithms.h>
#include <math.h>

int main(void) {
  /* A 3x3 grid plus duplicates: hull = 4 corners, layers 0 (corners), 1 (edge midpoints), 2 (centre). */
  datamunge_geometry_Point2D grid[11];
  const datamunge_geometry_Point2D square[4] = {{0, 0}, {2, 0}, {2, 2}, {0, 2}};
  const datamunge_geometry_Point2D hexagon[6] = {{2, 0}, {1, 1.7}, {-1, 1.7}, {-2, 0}, {-1, -1.7}, {1, -1.7}};
  const datamunge_geometry_Point2D far = {10, 0}, two[2] = {{3, 1}, {1, 5}}, nan_pt[1] = {{NAN, 0}};
  datamunge_geometry_ChanOptions   o = datamunge_geometry_ChanOptions_default();
  datamunge_geometry_ChanResult    r;
  datamunge_geometry_TangentSearch t;
  datamunge_geometry_Point2D*      cloud = NULL;
  size_t                           count = 0, i;
  int                              layers[11];
  int                              x, y, k = 0;

  for (y = 0; y < 3; ++y)
    for (x = 0; x < 3; ++x) {
      grid[k].x   = x;
      grid[k++].y = y;
    }
  grid[9]  = grid[0];
  grid[10] = grid[4];
  CHECK(o.initial_m == 4 && o.square_guess == 1 && o.binary_tangent == 1 && o.record_geometry == 0);

  CHECK_OK(datamunge_geometry_chans_algorithm_trace(grid, 11, NULL, &r));
  CHECK(r.distinct_points == 9 && r.hull_count == 4 && r.round_count >= 1);
  CHECK(r.hull[0].x == 0 && r.hull[0].y == 0 && r.hull[1].x == 2 && r.hull[1].y == 0);
  CHECK(r.rounds[r.round_count - 1].completed == 1 && r.orientation_tests > 0);
  CHECK(r.rounds[0].group_hull_offsets == NULL);
  datamunge_geometry_ChanResult_free(&r);
  o.record_geometry = 1;
  o.initial_m       = 3;
  o.binary_tangent  = 0;
  CHECK_OK(datamunge_geometry_chans_algorithm_trace(grid, 9, &o, &r));
  CHECK(r.hull_count == 4 && r.rounds[0].m == 3 && r.rounds[0].groups == 3);
  CHECK(r.rounds[0].group_hull_offsets[3] == (size_t)r.rounds[0].group_hull_vertices);
  CHECK(r.rounds[0].wrap_path_count == (size_t)r.rounds[0].wrap_steps);
  datamunge_geometry_ChanResult_free(&r);
  CHECK_OK(datamunge_geometry_chans_algorithm_trace(two, 2, NULL, &r));
  CHECK(r.hull_count == 2 && r.hull[0].x == 1 && r.round_count == 0); /* sorted by (x, y) */
  datamunge_geometry_ChanResult_free(&r);

  CHECK_OK(datamunge_geometry_convex_polygon_tangent(hexagon, 6, far, &t));
  CHECK(t.index >= 0 && t.probe_count >= 1 && t.orientation_tests > 0);
  for (i = 0; i < 6; ++i) CHECK(datamunge_geometry_cross(far, hexagon[t.index], hexagon[i]) >= 0.0);
  CHECK(t.index == 1); /* (1, 1.7): every vertex lies left of the ray from (10, 0) */
  datamunge_geometry_TangentSearch_free(&t);
  CHECK_OK(datamunge_geometry_convex_polygon_tangent(square, 0, far, &t));
  CHECK(t.index == -1);
  CHECK_OK(datamunge_geometry_convex_polygon_tangent(square, 3, far, &t));
  CHECK(t.probe_count == 3);
  datamunge_geometry_TangentSearch_free(&t);

  CHECK_OK(datamunge_geometry_convex_layers(grid, 11, layers));
  CHECK(layers[0] == 0 && layers[2] == 0 && layers[1] == 1 && layers[4] == 2 && layers[9] == 0 && layers[10] == 2);
  CHECK_STATUS(datamunge_geometry_convex_layers(nan_pt, 1, layers), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "convex_layers: nonfinite coordinate");

  CHECK_OK(datamunge_geometry_random_point_cloud(100, DATAMUNGE_GEOMETRY_POINT_CLOUD_DISK, 7, &cloud, &count));
  CHECK(count == 100);
  for (i = 0; i < count; ++i) {
    CHECK(cloud[i].x * cloud[i].x + cloud[i].y * cloud[i].y <= 1.0 + 1e-5);
    CHECK(cloud[i].x * 1048576.0 == floor(cloud[i].x * 1048576.0));
  }
  datamunge_free(cloud);
  CHECK_OK(datamunge_geometry_random_point_cloud(9, DATAMUNGE_GEOMETRY_POINT_CLOUD_PARABOLA, 1, &cloud, &count));
  {
    double sum = 0;
    for (i = 0; i < count; ++i) {
      CHECK(cloud[i].y == cloud[i].x * cloud[i].x);
      sum += cloud[i].x;
    }
    CHECK(count == 9 && sum == -4.0 + 4.0 - 0.0); /* a permutation of -4..4 */
  }
  CHECK_OK(datamunge_geometry_chans_algorithm_trace(cloud, count, NULL, &r));
  CHECK(r.hull_count == 9); /* convex position */
  datamunge_geometry_ChanResult_free(&r);
  datamunge_free(cloud);
  CHECK_OK(datamunge_geometry_random_point_cloud(-3, DATAMUNGE_GEOMETRY_POINT_CLOUD_SQUARE, 1, &cloud, &count));
  CHECK(count == 0 && cloud == NULL);
  return check_finish();
}
