/* C tests for algebra/polynomial_roots.h. */
#include <datamunge/algebra/polynomial_roots.h>
#include <datamunge/base/alloc.h>

#include "../check.h"

int main(void) {
  /* (x - 2)(x - 3) = x^2 - 5x + 6 */
  const double quad[3] = {6, -5, 1};
  /* x^2 + 1 */
  const double circle[3] = {1, 0, 1};
  /* x^2 (2x - 1)(x + 3) = 2x^4 + 5x^3 - 3x^2 */
  const double mixed[5] = {0, 0, -3, 5, 2};
  const double frac[2] = {0.5, 1};
  const double constant[1] = {4};
  datamunge_algebra_Complex* z = NULL;
  double* r = NULL;
  size_t count = 0, k;
  double lo = 1e9, hi = -1e9;

  CHECK_OK(datamunge_algebra_complex_roots(quad, 3, 200, 1e-12, &z, &count));
  CHECK(count == 2);
  for (k = 0; k < count; ++k) {
    CHECK_NEAR(z[k].im, 0.0, 1e-9);
    if (z[k].re < lo) lo = z[k].re;
    if (z[k].re > hi) hi = z[k].re;
  }
  CHECK_NEAR(lo, 2.0, 1e-9);
  CHECK_NEAR(hi, 3.0, 1e-9);
  datamunge_free(z);
  CHECK_OK(datamunge_algebra_complex_roots(circle, 3, 200, 1e-12, &z, &count));
  CHECK(count == 2);
  CHECK_NEAR(fabs(z[0].im), 1.0, 1e-9);
  CHECK_NEAR(z[0].im, -z[1].im, 1e-9);
  datamunge_free(z);
  CHECK_STATUS(datamunge_algebra_complex_roots(constant, 1, 200, 1e-12, &z, &count), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "complex_roots: p must have degree >= 1");
  CHECK_STATUS(datamunge_algebra_complex_roots(NULL, 0, 200, 1e-12, &z, &count), DATAMUNGE_INVALID_ARGUMENT);

  CHECK_OK(datamunge_algebra_rational_roots(mixed, 5, 1e-9, &r, &count));
  CHECK(count == 3);
  CHECK(r[0] == -3.0 && r[1] == 0.0 && r[2] == 0.5);
  datamunge_free(r);
  CHECK_OK(datamunge_algebra_rational_roots(circle, 3, 1e-9, &r, &count));
  CHECK(count == 0 && r == NULL);
  CHECK_OK(datamunge_algebra_rational_roots(constant, 1, 1e-9, &r, &count));
  CHECK(count == 0);
  CHECK_STATUS(datamunge_algebra_rational_roots(frac, 2, 1e-9, &r, &count), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "rational_roots: p must have (near-)integer coefficients");
  return check_finish();
}
