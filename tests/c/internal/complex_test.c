/** @file complex_test.c
 *  @brief Exercise native and software complex multiplication and division. */
#include <float.h>
#include <math.h>

#include "../../../src/datamunge/base/platform/complex.h"
#include "../check.h"

int main(void) {
  const datamunge_complex a = datamunge_complex_make(3, 4);
  const datamunge_complex b = datamunge_complex_make(1, -2);
  const datamunge_complex product = datamunge_complex_mul(a, b);
  CHECK(datamunge_complex_re(product) == 11);
  CHECK(datamunge_complex_im(product) == -2);
  const datamunge_complex quotient = datamunge_complex_div(product, b);
  CHECK(datamunge_complex_re(quotient) == 3);
  CHECK(datamunge_complex_im(quotient) == 4);

  const datamunge_complex negative_zero = datamunge_complex_make(2.0, -0.0);
  CHECK(signbit(datamunge_complex_im(datamunge_complex_add_real(1.0, negative_zero))));
  CHECK(signbit(datamunge_complex_im(datamunge_complex_div_real(negative_zero, 2.0))));

  const double tiny = nextafter(0.0, 1.0);
  const datamunge_complex tiny_pair = datamunge_complex_make(tiny, tiny);
  const datamunge_complex tiny_identity = datamunge_complex_div(tiny_pair, tiny_pair);
  CHECK(datamunge_complex_re(tiny_identity) == 1.0);
  CHECK(datamunge_complex_im(tiny_identity) == 0.0);

  const datamunge_complex huge_pair = datamunge_complex_make(DBL_MAX, DBL_MAX);
  const datamunge_complex huge_identity = datamunge_complex_div(huge_pair, huge_pair);
  CHECK(datamunge_complex_re(huge_identity) == 1.0);
  CHECK(datamunge_complex_im(huge_identity) == 0.0);

  const datamunge_complex pole = datamunge_complex_div(a, datamunge_complex_make(-0.0, 0.0));
  CHECK(isinf(datamunge_complex_re(pole)) && signbit(datamunge_complex_re(pole)));
  CHECK(isinf(datamunge_complex_im(pole)) && signbit(datamunge_complex_im(pole)));

  const datamunge_complex_long z = datamunge_complex_long_make(3.L, 4.L);
  const datamunge_complex_long w = datamunge_complex_long_mul(z, datamunge_complex_long_make(1.L, -2.L));
  CHECK(datamunge_complex_long_re(w) == 11.L);
  CHECK(datamunge_complex_long_im(w) == -2.L);
  return check_finish();
}
