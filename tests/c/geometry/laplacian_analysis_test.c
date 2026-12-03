/** @file laplacian_analysis_test.c
 *  @brief C tests for datamunge/geometry/laplacian_analysis.h. */
#include "../check.h"

#include <datamunge/geometry/laplacian_analysis.h>

#include <float.h>
#include <math.h>

static datamunge_geometry_Point2D P(double x, double y) {
  datamunge_geometry_Point2D p;
  p.x = x;
  p.y = y;
  return p;
}

int main(void) {
  datamunge_geometry_LaplacianCurveStudy d, e;
  datamunge_geometry_laplacian_demo_curve(&d);
  datamunge_geometry_laplacian_demo_curve(&e);
  CHECK(d.fixed[0] == 1 && d.fixed[40] == 1 && d.fixed[1] == 0 && d.fixed[39] == 0);
  CHECK(d.vertices[0].y == d.reference[0].y && d.vertices[40].y == d.reference[40].y);
  CHECK(d.reference[12].x == 12 && d.reference[12].y == 8. * sin(2.));
  int noise_ok = 1, same = 1;
  for (int i = 1; i < 40; ++i) {
    const double n = d.vertices[i].y - d.reference[i].y;
    noise_ok &= n >= -3.0000001 && n < 3.0000001 && d.vertices[i].x == i;
    same &= d.vertices[i].y == e.vertices[i].y;
  }
  CHECK(noise_ok && same);
  CHECK(d.neighbor_offsets[0] == 0 && d.neighbor_offsets[1] == 1 && d.neighbor_offsets[41] == 80);
  CHECK(d.neighbors[0] == 1);
  CHECK(d.neighbors[d.neighbor_offsets[5]] == 4 && d.neighbors[d.neighbor_offsets[5] + 1] == 6);
  CHECK(d.neighbors[79] == 39);

  long double m = 0;
  const datamunge_geometry_Point2D a[2] = {P(0, 0), P(1, 1)}, b[2] = {P(3, 4), P(1, 1)};
  CHECK_OK(datamunge_geometry_laplacian_point_mse(a, 1, b, 1, &m));
  CHECK(m == 25);
  CHECK_OK(datamunge_geometry_laplacian_point_mse(a, 2, b, 2, &m));
  CHECK(m == 12.5L);
  CHECK_STATUS(datamunge_geometry_laplacian_point_mse(a, 0, b, 0, &m), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Laplacian point MSE shape");
  CHECK_STATUS(datamunge_geometry_laplacian_point_mse(a, 2, b, 1, &m), DATAMUNGE_INVALID_ARGUMENT);
  const datamunge_geometry_Point2D bad[1] = {P(NAN, 0)};
  CHECK_STATUS(datamunge_geometry_laplacian_point_mse(a, 1, bad, 1, &m), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Laplacian point MSE finite data");
  const datamunge_geometry_Point2D big[1] = {P(1.7e308, -1.7e308)};
#if LDBL_MAX_EXP > DBL_MAX_EXP
  /* a wider long double does not overflow for double extremes */
  CHECK_OK(datamunge_geometry_laplacian_point_mse(a, 1, big, 1, &m));
  CHECK(isfinite(m) && m > (long double)DBL_MAX);
#else
  CHECK_STATUS(datamunge_geometry_laplacian_point_mse(a, 1, big, 1, &m), DATAMUNGE_OVERFLOW);
#endif
  return check_finish();
}
