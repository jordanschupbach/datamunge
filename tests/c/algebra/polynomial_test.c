/** @file polynomial_test.c
 *  @brief C tests for dense univariate polynomials (datamunge/algebra/polynomial.h). */
#include <datamunge/algebra/polynomial.h>

#include <datamunge/base/alloc.h>

#include "../check.h"

int main(void) {
  const double p[3] = {1.0, -3.0, 2.0}; /* 2x^2 - 3x + 1 = (2x - 1)(x - 1) */
  const double q[2] = {-1.0, 1.0};      /* x - 1 */
  const double padded[4] = {5.0, 0.0, 0.0, 0.0};
  double out[8];
  CHECK(datamunge_algebra_polynomial_trim(padded, 4) == 1 && datamunge_algebra_polynomial_trim(NULL, 0) == 1);
  CHECK(datamunge_algebra_polynomial_is_zero(NULL, 0) && !datamunge_algebra_polynomial_is_zero(p, 3));
  CHECK(datamunge_algebra_polynomial_evaluate(p, 3, 2.0) == 3.0);
  CHECK(datamunge_algebra_polynomial_derivative(p, 3, out) == 2 && out[0] == -3.0 && out[1] == 4.0);
  CHECK(datamunge_algebra_polynomial_derivative(padded, 1, out) == 1 && out[0] == 0.0);
  CHECK(datamunge_algebra_polynomial_antiderivative(q, 2, out) == 3 && out[0] == 0.0 && out[1] == -1.0 &&
        out[2] == 0.5);
  CHECK(datamunge_algebra_polynomial_add(p, 3, q, 2, false, out) == 3 && out[0] == 0.0 && out[1] == -2.0);
  const double neg[3] = {-1.0, 3.0, -2.0};
  CHECK(datamunge_algebra_polynomial_add(p, 3, neg, 3, false, out) == 1 && out[0] == 0.0);
  CHECK(datamunge_algebra_polynomial_add(p, 3, p, 3, true, out) == 1);
  CHECK(datamunge_algebra_polynomial_multiply(q, 2, q, 2, out) == 3 && out[0] == 1.0 && out[1] == -2.0 &&
        out[2] == 1.0);
  CHECK(datamunge_algebra_polynomial_multiply(p, 3, NULL, 0, out) == 1 && out[0] == 0.0);
  CHECK(datamunge_algebra_polynomial_scale(p, 3, 0.0, out) == 1);
  CHECK(datamunge_algebra_polynomial_negate(q, 2, out) == 2 && out[0] == 1.0 && out[1] == -1.0);

  double quo[3], rem[3];
  size_t nq = 0, nr = 0;
  CHECK_OK(datamunge_algebra_polynomial_divmod(p, 3, q, 2, quo, &nq, rem, &nr));
  CHECK(nq == 2 && quo[0] == -1.0 && quo[1] == 2.0 && nr == 1 && rem[0] == 0.0);
  CHECK_OK(datamunge_algebra_polynomial_divmod(q, 2, p, 3, quo, &nq, rem, &nr));
  CHECK(nq == 1 && quo[0] == 0.0 && nr == 2 && rem[1] == 1.0);
  CHECK_STATUS(datamunge_algebra_polynomial_divmod(p, 3, padded + 1, 1, quo, &nq, rem, &nr),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "division by the zero polynomial");

  char* text = NULL;
  CHECK_OK(datamunge_algebra_polynomial_to_string(p, 3, &text));
  CHECK_STR(text, "2x^2 - 3x + 1");
  datamunge_free(text);
  const double lead_neg[3] = {0.5, 0.0, -1.0};
  CHECK_OK(datamunge_algebra_polynomial_to_string(lead_neg, 3, &text));
  CHECK_STR(text, "-x^2 + 0.5");
  datamunge_free(text);
  CHECK_OK(datamunge_algebra_polynomial_to_string(NULL, 0, &text));
  CHECK_STR(text, "0");
  datamunge_free(text);
  return check_finish();
}
