/* C tests for datamunge/algorithms/birkhoff_interpolation.h. */
#include <datamunge/algorithms/birkhoff_interpolation.h>

#include <math.h>

#include "../check.h"

int main(void) {
  /* p = 1 + 2x + 3x^2 + 4x^3 from values and second derivatives at -1 and 1. */
  const datamunge_algorithms_BirkhoffConstraint c[] = {{-1, 0, -2}, {-1, 2, -18}, {1, 0, 10}, {1, 2, 30}};
  double coeffs[4];
  size_t count = 0;
  CHECK_OK(datamunge_algorithms_birkhoff_polynomial(c, 4, coeffs, &count));
  CHECK(count == 4);
  for (int i = 0; i < 4; ++i) CHECK_NEAR(coeffs[i], i + 1.0, 1e-12);
  double v = 0;
  CHECK_OK(datamunge_algorithms_birkhoff_eval(coeffs, 4, 1, &v));
  CHECK_NEAR(v, 10, 1e-12);
  const double p[] = {1, 2, 3, 4};
  CHECK_OK(datamunge_algorithms_birkhoff_eval_derivative(p, 4, 1, 2, &v));
  CHECK(v == 30);
  CHECK_OK(datamunge_algorithms_birkhoff_eval_derivative(p, 4, 1, 4, &v));
  CHECK(v == 0);

  double m[4];
  const datamunge_algorithms_BirkhoffConstraint two[] = {{0, 0, 1}, {1, 1, 2}};
  CHECK_OK(datamunge_algorithms_birkhoff_matrix(two, 2, m));
  CHECK(m[0] == 1 && m[1] == 0 && m[2] == 0 && m[3] == 1);
  /* Two first-derivative conditions only: the constant is undetermined. */
  const datamunge_algorithms_BirkhoffConstraint bad[] = {{0, 1, 1}, {1, 1, 2}};
  CHECK_OK(datamunge_algorithms_birkhoff_polynomial(bad, 2, coeffs, &count));
  CHECK(count == 0);
  const datamunge_algorithms_BirkhoffConstraint neg[] = {{0, -1, 1}};
  CHECK_STATUS(datamunge_algorithms_birkhoff_polynomial(neg, 1, coeffs, &count), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "birkhoff: finite conditions with nonnegative orders required");
  CHECK_STATUS(datamunge_algorithms_birkhoff_eval_derivative(p, 4, 1, -1, &v), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_algorithms_birkhoff_eval(p, 4, NAN, &v), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "birkhoff: query must be finite");
  CHECK_STATUS(datamunge_algorithms_birkhoff_entry(200, 2, 1e10, &v), DATAMUNGE_OVERFLOW);
  CHECK_STR(datamunge_last_error(), "birkhoff: nonfinite arithmetic result");
  return check_finish();
}
