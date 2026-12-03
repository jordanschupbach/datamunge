/* C tests for datamunge/algorithms/bilinear_interpolation.h. */
#include <datamunge/algorithms/bilinear_interpolation.h>

#include <math.h>

#include "../check.h"

int main(void) {
  const double xs[] = {0, 2}, ys[] = {0, 4}, z[] = {0, 4, 2, 10};
  double v = 0;
  CHECK_OK(datamunge_algorithms_bilinear_interpolate(xs, 2, ys, 2, z, 4, 0.5, 3, &v));
  CHECK_NEAR(v, 4.25, 1e-15);
  /* Corners are exact; outside the grid extrapolates from the end cell. */
  CHECK_OK(datamunge_algorithms_bilinear_interpolate(xs, 2, ys, 2, z, 4, 2, 4, &v));
  CHECK(v == 10.0);
  CHECK_OK(datamunge_algorithms_bilinear_interpolate(xs, 2, ys, 2, z, 4, 4, 0, &v));
  CHECK_NEAR(v, 4.0, 1e-15);
  /* Uneven axes reproduce a + b x + c y + d x y. */
  const double ux[] = {0, 1, 3}, uy[] = {-1, 0.5, 2};
  double uz[9];
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) uz[i * 3 + j] = 1 + 2 * ux[i] - uy[j] + 0.5 * ux[i] * uy[j];
  CHECK_OK(datamunge_algorithms_bilinear_interpolate(ux, 3, uy, 3, uz, 9, 2.2, 1.1, &v));
  CHECK_NEAR(v, 1 + 4.4 - 1.1 + 0.5 * 2.2 * 1.1, 1e-12);

  CHECK_STATUS(datamunge_algorithms_bilinear_interpolate(xs, 1, ys, 2, z, 2, 0, 0, &v), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "bilinear_interpolate: axis needs two points");
  const double dec[] = {1, 0};
  CHECK_STATUS(datamunge_algorithms_bilinear_interpolate(dec, 2, ys, 2, z, 4, 0, 0, &v), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "bilinear_interpolate: axes must be finite and increasing");
  CHECK_STATUS(datamunge_algorithms_bilinear_interpolate(xs, 2, ys, 2, z, 3, 0, 0, &v), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "bilinear_interpolate: wrong grid size");
  CHECK_STATUS(datamunge_algorithms_bilinear_interpolate(xs, 2, ys, 2, z, 4, NAN, 0, &v), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "bilinear_interpolate: query must be finite");
  const double huge[] = {1e308, 0, -1e308, 0};
  CHECK_STATUS(datamunge_algorithms_bilinear_interpolate(xs, 2, ys, 2, huge, 4, -3, 0, &v), DATAMUNGE_OVERFLOW);
  CHECK_STR(datamunge_last_error(), "bilinear_interpolate: value overflow");
  return check_finish();
}
