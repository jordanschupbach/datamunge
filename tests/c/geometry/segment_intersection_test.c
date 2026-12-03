/** @file segment_intersection_test.c
 *  @brief C tests for datamunge/geometry/segment_intersection.h. */
#include "../check.h"

#include <datamunge/geometry/segment_intersection.h>

#include <math.h>

static datamunge_geometry_Point2D P(double x, double y) {
  datamunge_geometry_Point2D p;
  p.x = x;
  p.y = y;
  return p;
}

int main(void) {
  datamunge_geometry_Orientation o;
  CHECK_OK(datamunge_geometry_orientation(P(0, 0), P(1, 0), P(0, 1), &o));
  CHECK(o == DATAMUNGE_GEOMETRY_ORIENTATION_COUNTERCLOCKWISE);
  CHECK_OK(datamunge_geometry_orientation(P(0, 0), P(0, 1), P(1, 0), &o));
  CHECK(o == DATAMUNGE_GEOMETRY_ORIENTATION_CLOCKWISE);
  CHECK_OK(datamunge_geometry_orientation(P(0, 0), P(1, 1), P(2, 2), &o));
  CHECK(o == DATAMUNGE_GEOMETRY_ORIENTATION_COLLINEAR);
  CHECK_STATUS(datamunge_geometry_orientation(P(NAN, 0), P(1, 1), P(2, 2), &o), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "orientation: nonfinite coordinate");

  datamunge_geometry_SegmentIntersectionRun r;
  /* proper crossing at (1, 1) */
  CHECK_OK(datamunge_geometry_segment_intersection_run(P(0, 0), P(2, 2), P(0, 2), P(2, 0), 1, &r));
  CHECK(r.contact == DATAMUNGE_GEOMETRY_SEGMENT_CONTACT_POINT && r.point_constructed);
  CHECK(r.first.x == 1 && r.first.y == 1 && r.parameter == 0.5L);
  CHECK(r.orientation_tests == 4 && r.bounding_tests == 0);
  CHECK_OK(datamunge_geometry_segment_intersection_run(P(0, 0), P(2, 2), P(0, 2), P(2, 0), 0, &r));
  CHECK(r.contact == DATAMUNGE_GEOMETRY_SEGMENT_CONTACT_POINT && !r.point_constructed);
  /* collinear overlap */
  CHECK_OK(datamunge_geometry_segment_intersection_run(P(0, 0), P(3, 0), P(4, 0), P(1, 0), 1, &r));
  CHECK(r.contact == DATAMUNGE_GEOMETRY_SEGMENT_CONTACT_OVERLAP);
  CHECK(r.first.x == 1 && r.second.x == 3 && r.bounding_tests == 1);
  /* collinear touching / disjoint */
  CHECK_OK(datamunge_geometry_segment_intersection_run(P(0, 0), P(1, 0), P(1, 0), P(2, 0), 1, &r));
  CHECK(r.contact == DATAMUNGE_GEOMETRY_SEGMENT_CONTACT_POINT && r.first.x == 1);
  CHECK_OK(datamunge_geometry_segment_intersection_run(P(0, 0), P(1, 0), P(2, 0), P(3, 0), 1, &r));
  CHECK(r.contact == DATAMUNGE_GEOMETRY_SEGMENT_CONTACT_NONE && !r.point_constructed);
  /* T junction: endpoint on the other segment */
  CHECK_OK(datamunge_geometry_segment_intersection_run(P(0, 0), P(2, 0), P(1, 0), P(1, 5), 1, &r));
  CHECK(r.contact == DATAMUNGE_GEOMETRY_SEGMENT_CONTACT_POINT && r.first.x == 1 && r.first.y == 0);
  /* non-intersecting */
  CHECK_OK(datamunge_geometry_segment_intersection_run(P(0, 0), P(1, 0), P(0, 1), P(1, 2), 1, &r));
  CHECK(r.contact == DATAMUNGE_GEOMETRY_SEGMENT_CONTACT_NONE);
  CHECK_STATUS(datamunge_geometry_segment_intersection_run(P(0, 0), P(1, 0), P(0, INFINITY), P(1, 2), 1, &r),
               DATAMUNGE_INVALID_ARGUMENT);

  int found = 7;
  datamunge_geometry_Point2D x = P(9, 9);
  CHECK_OK(datamunge_geometry_line_intersection_point(P(0, 0), P(1, 1), P(0, 4), P(1, 3), &found, &x));
  CHECK(found == 1 && x.x == 2 && x.y == 2);
  x = P(9, 9);
  CHECK_OK(datamunge_geometry_line_intersection_point(P(0, 0), P(1, 1), P(0, 1), P(1, 2), &found, &x));
  CHECK(found == 0 && x.x == 9);
  CHECK_STATUS(datamunge_geometry_line_intersection_point(P(0, 0), P(1, NAN), P(0, 1), P(1, 2), &found, &x),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "cross_difference_sign: nonfinite coordinate");
  /* far extrapolation overflows the double range */
  CHECK_STATUS(datamunge_geometry_line_intersection_point(P(0, 0), P(1e-300, 1e300), P(1e308, 0), P(1e308, 1), &found, &x),
               DATAMUNGE_OVERFLOW);
  return check_finish();
}
