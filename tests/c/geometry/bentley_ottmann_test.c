/** @file bentley_ottmann_test.c
 *  @brief C tests for datamunge/geometry/bentley_ottmann.h. */
#include "../check.h"

#include <datamunge/base/alloc.h>
#include <datamunge/geometry/bentley_ottmann.h>

int main(void) {
  /* An X, a horizontal through its centre, and a far segment. */
  const datamunge_geometry_Segment s[4] = {
      {{0, 0}, {2, 2}}, {{0, 2}, {2, 0}}, {{-1, 1.5}, {3, 0.5}}, {{5, 5}, {6, 6}}};
  datamunge_geometry_SweepResult r;
  CHECK_OK(datamunge_geometry_bentley_ottmann_sweep(s, 4, &r));
  datamunge_geometry_SegmentIntersection* b = NULL;
  size_t nb = 0;
  CHECK_OK(datamunge_geometry_segment_intersections_brute(s, 4, &b, &nb));
  CHECK(nb == 3 && r.intersection_count == 3);
  CHECK(r.max_status == 3 && r.events >= 8);
  for (size_t i = 1; i < r.intersection_count; ++i)
    CHECK(r.intersections[i - 1].point.x <= r.intersections[i].point.x);
  for (size_t i = 0; i < r.intersection_count; ++i) CHECK(r.intersections[i].first < r.intersections[i].second);
  datamunge_free(b);
  datamunge_geometry_SweepResult_free(&r);
  CHECK(r.intersections == NULL);
  datamunge_geometry_SweepResult_free(NULL);

  /* Three segments through one point form one block. */
  const datamunge_geometry_Segment t[3] = {{{-1, -1}, {1, 1}}, {{-1, 1}, {1, -1}}, {{-1, 0}, {1, 0}}};
  CHECK_OK(datamunge_geometry_bentley_ottmann_sweep(t, 3, &r));
  CHECK(r.intersection_count == 3 && r.intersections[0].point.x == 0.0);
  datamunge_geometry_SweepResult_free(&r);

  /* Degenerate inputs (zero length, vertical, shared end points) stay memory-safe. */
  const datamunge_geometry_Segment d[4] = {{{1, 1}, {1, 1}}, {{1, 0}, {1, 3}}, {{0, 0}, {2, 2}}, {{0, 0}, {2, 0}}};
  CHECK_OK(datamunge_geometry_bentley_ottmann_sweep(d, 4, &r));
  datamunge_geometry_SweepResult_free(&r);
  CHECK_OK(datamunge_geometry_bentley_ottmann_sweep(NULL, 0, &r));
  CHECK(r.intersection_count == 0 && r.events == 0);

  datamunge_geometry_Point2D p = {7, 7};
  const datamunge_geometry_Point2D A = {0, 0}, B = {2, 0}, C = {1, -1}, D = {1, 1}, E = {2, 1};
  CHECK(datamunge_geometry_proper_intersection(A, B, C, D, &p) && p.x == 1.0 && p.y == 0.0);
  p.x = 7;
  CHECK(!datamunge_geometry_proper_intersection(A, B, B, E, &p) && p.x == 7.0);

  const double left[3] = {1, 2, 3}, right[3] = {3, 2, 1}, flat[3] = {4, 4, 4};
  datamunge_geometry_Segment* seg = NULL;
  CHECK_OK(datamunge_geometry_parallel_coordinate_segments(left, 3, right, 3, 0.0, &seg));
  CHECK(seg[0].a.x == 0.0 && seg[0].a.y == 0.0 && seg[0].b.x == 1.0 && seg[0].b.y == 1.0 && seg[1].a.y == 0.5);
  datamunge_free(seg);
  CHECK_OK(datamunge_geometry_parallel_coordinate_segments(flat, 3, right, 3, 0.25, &seg));
  CHECK(seg[2].a.y == 1.0 && seg[2].b.y == 0.5);
  datamunge_free(seg);
  CHECK_STATUS(datamunge_geometry_parallel_coordinate_segments(left, 3, right, 2, 0.0, &seg),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "parallel_coordinate_segments: lengths differ");
  return check_finish();
}
