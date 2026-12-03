/** @file incircle_test.c
 *  @brief C tests for datamunge/geometry/incircle.h. */
#include "../check.h"

#include <datamunge/geometry/incircle.h>

#include <math.h>

static datamunge_geometry_Point2D P(double x, double y) {
  datamunge_geometry_Point2D p;
  p.x = x;
  p.y = y;
  return p;
}

int main(void) {
  int s = 7;
  CHECK_OK(datamunge_geometry_incircle_sign(P(0, 0), P(4, 0), P(0, 4), P(1, 1), &s));
  CHECK(s == 1);
  CHECK_OK(datamunge_geometry_incircle_sign(P(0, 0), P(4, 0), P(0, 4), P(4, 4), &s));
  CHECK(s == 0);
  CHECK_OK(datamunge_geometry_incircle_sign(P(0, 0), P(4, 0), P(0, 4), P(5, 5), &s));
  CHECK(s == -1);
  /* clockwise reverses the meaning */
  CHECK_OK(datamunge_geometry_incircle_sign(P(0, 0), P(0, 4), P(4, 0), P(1, 1), &s));
  CHECK(s == -1);
  /* tiny perturbation off the circle is detected exactly */
  CHECK_OK(datamunge_geometry_incircle_sign(P(1, 0), P(0, 1), P(-1, 0), P(0, nextafter(-1.0, 0.0)), &s));
  CHECK(s == 1);
  CHECK_OK(datamunge_geometry_incircle_sign(P(1, 0), P(0, 1), P(-1, 0), P(0, nextafter(-1.0, -2.0)), &s));
  CHECK(s == -1);
  /* extreme magnitudes */
  CHECK_OK(datamunge_geometry_incircle_sign(P(1e300, 0), P(0, 1e300), P(-1e300, 0), P(0, 0), &s));
  CHECK(s == 1);
  CHECK_OK(datamunge_geometry_incircle_sign(P(5e-324, 0), P(0, 5e-324), P(-5e-324, 0), P(0, -5e-324), &s));
  CHECK(s == 0);
  s = 9;
  CHECK_STATUS(datamunge_geometry_incircle_sign(P(0, 0), P(1, 0), P(0, 1), P(NAN, 0), &s), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "incircle: nonfinite coordinate");
  CHECK(s == 9);
  CHECK_STATUS(datamunge_geometry_incircle_sign(P(INFINITY, 0), P(1, 0), P(0, 1), P(0, 0), &s),
               DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
