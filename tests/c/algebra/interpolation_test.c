/** @file interpolation_test.c
 *  @brief C tests for datamunge/algebra/interpolation.h.
 */
#include "../check.h"

#include <datamunge/algebra/interpolation.h>

int main(void) {
  /* y = 2x^2 - 3x + 1 through x = 0, 1, 2. */
  const double xs[3] = {0.0, 1.0, 2.0};
  const double ys[3] = {1.0, 0.0, 3.0};
  double out[3];
  size_t n = 0;
  CHECK_OK(datamunge_algebra_lagrange_interpolate(xs, 3, ys, 3, out, &n));
  CHECK(n == 3);
  CHECK_NEAR(out[0], 1.0, 1e-12);
  CHECK_NEAR(out[1], -3.0, 1e-12);
  CHECK_NEAR(out[2], 2.0, 1e-12);
  CHECK_OK(datamunge_algebra_newton_interpolate(xs, 3, ys, 3, out, &n));
  CHECK(n == 3);
  CHECK_NEAR(out[0], 1.0, 1e-12);
  CHECK_NEAR(out[1], -3.0, 1e-12);
  CHECK_NEAR(out[2], 2.0, 1e-12);

  /* Collinear points give a trimmed degree-1 result. */
  const double ys2[3] = {1.0, 3.0, 5.0};
  CHECK_OK(datamunge_algebra_lagrange_interpolate(xs, 3, ys2, 3, out, &n));
  CHECK(n == 2);
  CHECK_NEAR(out[0], 1.0, 1e-12);
  CHECK_NEAR(out[1], 2.0, 1e-12);
  /* A single point is a constant. */
  CHECK_OK(datamunge_algebra_newton_interpolate(xs, 1, ys, 1, out, &n));
  CHECK(n == 1 && out[0] == 1.0);
  /* Constant zero data is the zero polynomial. */
  const double zeros[3] = {0.0, 0.0, 0.0};
  CHECK_OK(datamunge_algebra_lagrange_interpolate(xs, 3, zeros, 3, out, &n));
  CHECK(n == 1 && out[0] == 0.0);

  CHECK_STATUS(datamunge_algebra_lagrange_interpolate(xs, 3, ys, 2, out, &n), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "xs/ys must be the same nonzero size");
  CHECK_STATUS(datamunge_algebra_newton_interpolate(xs, 0, ys, 0, out, &n), DATAMUNGE_INVALID_ARGUMENT);
  const double dup[3] = {0.0, 1.0, 0.0};
  CHECK_STATUS(datamunge_algebra_lagrange_interpolate(dup, 3, ys, 3, out, &n), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "xs must not contain duplicate values");
  const double dup2[3] = {0.0, 1.0, 1.0};
  CHECK_STATUS(datamunge_algebra_newton_interpolate(dup2, 3, ys, 3, out, &n), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "xs must not contain duplicate values");
  return check_finish();
}
