/** @file modular_test.c
 *  @brief C tests for datamunge/algebra/modular.h. */
#include <datamunge/algebra/modular.h>

#include "../check.h"

int main(void) {
  double x = -1;
  CHECK(datamunge_algebra_to_integer(2.5) == 3 && datamunge_algebra_to_integer(-2.5) == -3);
  CHECK_OK(datamunge_algebra_mod_pow(2, 10, 1000, &x));
  CHECK(x == 24.0);
  CHECK_OK(datamunge_algebra_mod_pow(-3, 3, 7, &x)); /* -27 mod 7 = 1 */
  CHECK(x == 1.0);
  CHECK_OK(datamunge_algebra_mod_pow(5, 0, 1, &x));
  CHECK(x == 0.0);
  CHECK_STATUS(datamunge_algebra_mod_pow(2, 3, 0, &x), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "modulus must be positive");
  CHECK_STATUS(datamunge_algebra_mod_pow(2, -1, 5, &x), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "exponent must be nonnegative");

  CHECK_OK(datamunge_algebra_mod_inverse(3, 11, &x));
  CHECK(x == 4.0);
  CHECK_OK(datamunge_algebra_mod_inverse(-3, 11, &x));
  CHECK(x == 7.0);
  CHECK_STATUS(datamunge_algebra_mod_inverse(4, 8, &x), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "a has no inverse mod m (gcd(a, m) != 1)");

  const double r[3] = {2, 3, 2}, m[3] = {3, 5, 7};
  CHECK_OK(datamunge_algebra_crt(r, 3, m, 3, &x));
  CHECK(x == 23.0);
  const double m2[2] = {4, 6};
  CHECK_STATUS(datamunge_algebra_crt(r, 2, m2, 2, &x), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "a has no inverse mod m (gcd(a, m) != 1)");
  CHECK_STATUS(datamunge_algebra_crt(r, 3, m, 2, &x), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "remainders/moduli must be the same nonzero size");
  const double neg[2] = {3, -5};
  CHECK_STATUS(datamunge_algebra_crt(r, 2, neg, 2, &x), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "moduli must be positive");
  const double big[2] = {4294967311.0, 4294967291.0};
  CHECK_STATUS(datamunge_algebra_crt(r, 2, big, 2, &x), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "combined modulus exceeds exact double range (2^53)");
  return check_finish();
}
