/** @file poly_gcd_test.c
 *  @brief C tests for datamunge/algebra/poly_gcd.h.
 */
#include "../check.h"

#include <datamunge/algebra/poly_gcd.h>

int main(void) {
  double out[4];
  const double p[3] = {4.0, 2.0, 2.0};
  CHECK(datamunge_algebra_monic(p, 3, out) == 3);
  CHECK(out[0] == 2.0 && out[1] == 1.0 && out[2] == 1.0);
  const double z[1] = {0.0};
  CHECK(datamunge_algebra_monic(z, 1, out) == 1 && out[0] == 0.0);
  CHECK(datamunge_algebra_monic(NULL, 0, out) == 1 && out[0] == 0.0);

  /* a = (x-1)(x-2) = x^2 - 3x + 2, b = (x-1)(x+3) = x^2 + 2x - 3; gcd = x - 1. */
  const double a[3] = {2.0, -3.0, 1.0}, b[3] = {-3.0, 2.0, 1.0};
  size_t n = 0;
  CHECK_OK(datamunge_algebra_poly_gcd(a, 3, b, 3, out, &n));
  CHECK(n == 2);
  CHECK_NEAR(out[0], -1.0, 1e-12);
  CHECK_NEAR(out[1], 1.0, 1e-12);
  CHECK_OK(datamunge_algebra_poly_gcd_pseudo_remainder_sequence(a, 3, b, 3, out, &n));
  CHECK(n == 2);
  CHECK_NEAR(out[0], -1.0, 1e-12);
  CHECK_NEAR(out[1], 1.0, 1e-12);
  /* gcd with zero is monic(a). */
  CHECK_OK(datamunge_algebra_poly_gcd(p, 3, z, 1, out, &n));
  CHECK(n == 3 && out[0] == 2.0 && out[2] == 1.0);
  CHECK_OK(datamunge_algebra_poly_gcd_pseudo_remainder_sequence(z, 1, p, 3, out, &n));
  CHECK(n == 3 && out[2] == 1.0);

  datamunge_algebra_PolyExtendedGcdResult r;
  CHECK_OK(datamunge_algebra_poly_extended_gcd(a, 3, b, 3, &r));
  CHECK(r.gcd_size == 2);
  CHECK_NEAR(r.gcd[0], -1.0, 1e-12);
  CHECK_NEAR(r.gcd[1], 1.0, 1e-12);
  /* s a + t b == gcd at a few points. */
  for (double x = -2.0; x <= 2.0; x += 1.0) {
    double sa = 0, sb = 0, pa = 0, pb = 0, g = 0;
    for (size_t i = r.s_size; i-- > 0;) sa = sa * x + r.s[i];
    for (size_t i = r.t_size; i-- > 0;) sb = sb * x + r.t[i];
    for (size_t i = 3; i-- > 0;) pa = pa * x + a[i];
    for (size_t i = 3; i-- > 0;) pb = pb * x + b[i];
    g = r.gcd[1] * x + r.gcd[0];
    CHECK_NEAR(sa * pa + sb * pb, g, 1e-12);
  }
  datamunge_algebra_PolyExtendedGcdResult_free(&r);
  CHECK(r.gcd == NULL && r.s == NULL);
  datamunge_algebra_PolyExtendedGcdResult_free(NULL);
  CHECK_OK(datamunge_algebra_poly_extended_gcd(z, 1, z, 1, &r));
  CHECK(r.gcd_size == 1 && r.gcd[0] == 0.0 && r.s[0] == 1.0 && r.t[0] == 0.0);
  datamunge_algebra_PolyExtendedGcdResult_free(&r);

  const double tiny[2] = {1e-12, 1e-12}, big[2] = {1.0, 2.0};
  CHECK(datamunge_algebra_poly_is_negligible_remainder(tiny, 2, big, 2, 1e-9));
  CHECK(!datamunge_algebra_poly_is_negligible_remainder(big, 2, tiny, 2, 1e-9));
  CHECK(datamunge_algebra_poly_is_negligible_remainder(z, 1, big, 2, 1e-9));
  CHECK(datamunge_algebra_poly_is_negligible_remainder(big, 2, z, 1, 1e-9));
  return check_finish();
}
