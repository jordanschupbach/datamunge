/** @file orientation_test.c
 *  @brief C tests for datamunge/geometry/orientation.h. */
#include "../check.h"

#include <datamunge/geometry/orientation.h>

int main(void) {
  const datamunge_geometry_Point2D o = {0, 0}, x = {1, 0}, y = {0, 1};
  int s = 9;
  CHECK_OK(datamunge_geometry_orientation_sign(o, x, y, &s));
  CHECK(s == 1);
  CHECK_OK(datamunge_geometry_orientation_sign(o, y, x, &s));
  CHECK(s == -1);
  const datamunge_geometry_Point2D far = {2, 0};
  CHECK_OK(datamunge_geometry_orientation_sign(o, x, far, &s));
  CHECK(s == 0);
  /* The double determinant rounds to zero; the exact sign does not. */
  const datamunge_geometry_Point2D a = {0.5, 0.5}, b = {12, 12}, c = {24, 24.000000000000004};
  CHECK_OK(datamunge_geometry_orientation_sign(a, b, c, &s));
  CHECK(s == 1);
  const datamunge_geometry_Point2D t1 = {1e-320, 0}, t2 = {0, 1e-320};
  CHECK_OK(datamunge_geometry_orientation_sign(o, t1, t2, &s));
  CHECK(s == 1);
  const datamunge_geometry_Point2D h1 = {1e308, -1e308}, h2 = {-1e308, 1e308};
  CHECK_OK(datamunge_geometry_orientation_sign(o, h1, h2, &s));
  CHECK(s == 0);

  /* (b - a) x (p - q). */
  CHECK_OK(datamunge_geometry_cross_difference_sign(o, x, y, o, &s));
  CHECK(s == 1);
  CHECK_OK(datamunge_geometry_cross_difference_sign(o, x, o, y, &s));
  CHECK(s == -1);
  CHECK_OK(datamunge_geometry_cross_difference_sign(o, x, y, (datamunge_geometry_Point2D){5, 1}, &s));
  CHECK(s == 0);

  long double q = 0;
  const datamunge_geometry_Point2D y3 = {0, 3};
  CHECK_OK(datamunge_geometry_cross_difference_ratio(o, x, y3, o, o, x, y, o, &q));
  CHECK(q == 3.0L);
  CHECK_OK(datamunge_geometry_cross_difference_ratio(o, x, o, far, o, x, o, y, &q));
  CHECK(q == 0.0L);
  CHECK_OK(datamunge_geometry_cross_difference_ratio(o, x, o, y, o, x, y3, o, &q));
  CHECK_NEAR((double)q, -1.0 / 3.0, 1e-18);
  CHECK_STATUS(datamunge_geometry_cross_difference_ratio(o, x, o, y, o, x, o, far, &q), DATAMUNGE_DOMAIN_ERROR);
  CHECK_STR(datamunge_last_error(), "cross quotient: exact zero denominator");

  const datamunge_geometry_Point2D bad = {NAN, 0};
  CHECK_STATUS(datamunge_geometry_orientation_sign(o, x, bad, &s), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "orientation: nonfinite coordinate");
  CHECK_STATUS(datamunge_geometry_cross_difference_sign(o, x, bad, y, &s), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "cross_difference_sign: nonfinite coordinate");
  CHECK_STATUS(datamunge_geometry_cross_difference_ratio(o, x, o, y, bad, x, o, y, &q), DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
