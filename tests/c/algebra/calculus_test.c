/* C tests for algebra/calculus.h: adaptive Simpson quadrature and Taylor coefficients. */
#include <datamunge/algebra/calculus.h>

#include <math.h>

#include "../check.h"

typedef datamunge_algebra_ExprNode N;

int main(void) {
  N *x = NULL, *y = NULL, *f = NULL, *g = NULL;
  const N* unbound = NULL;
  double out = 0.0, c[6];
  const datamunge_text vx = datamunge_text_of("x");

  CHECK_OK(datamunge_algebra_ExprNode_variable(vx, &x));
  CHECK_OK(datamunge_algebra_ExprNode_variable(datamunge_text_of("y"), &y));
  CHECK_OK(datamunge_algebra_ExprNode_unary(DATAMUNGE_ALGEBRA_EXPR_SIN, x, &f));

  /* Simpson is exact for cubics; the adaptive integral of sin over [0, pi] is 2. */
  CHECK_OK(datamunge_algebra_simpson_estimate(x, vx, 0.0, 2.0, &out, NULL));
  CHECK(out == 2.0);
  CHECK_OK(datamunge_algebra_definite_integral(f, vx, 0.0, 3.14159265358979323846, 1e-10, 50, &out, &unbound));
  CHECK_NEAR(out, 2.0, 1e-9);
  CHECK(unbound == NULL);
  CHECK_OK(datamunge_algebra_definite_integral(f, vx, 3.14159265358979323846, 0.0, 1e-10, 50, &out, NULL));
  CHECK_NEAR(out, -2.0, 1e-9);
  CHECK_OK(datamunge_algebra_definite_integral(f, vx, 1.0, 1.0, 1e-10, 50, &out, NULL));
  CHECK(out == 0.0);
  /* Depth 0 is a single Richardson-corrected step. */
  CHECK_OK(datamunge_algebra_adaptive_simpson_recurse(x, vx, 0.0, 1.0, 0.5, 1e-9, 0, &out, NULL));
  CHECK(out == 0.5);

  /* Taylor series of sin around 0: 0, 1, 0, -1/6, 0, 1/120. */
  CHECK_OK(datamunge_algebra_taylor_series(f, vx, 0.0, 5, c, &unbound));
  CHECK(c[0] == 0.0 && c[1] == 1.0 && c[2] == 0.0);
  CHECK_NEAR(c[3], -1.0 / 6.0, 1e-16);
  CHECK_NEAR(c[5], 1.0 / 120.0, 1e-17);
  CHECK_STATUS(datamunge_algebra_taylor_series(f, vx, 0.0, -1, c, NULL), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "taylor_series: order must be nonnegative");

  /* Unbound names and variable exponents. */
  CHECK_OK(datamunge_algebra_ExprNode_binary(DATAMUNGE_ALGEBRA_EXPR_ADD, x, y, &g));
  CHECK_STATUS(datamunge_algebra_definite_integral(g, vx, 0.0, 1.0, 1e-9, 50, &out, &unbound),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "no binding provided for variable 'y'");
  CHECK(unbound == y);
  CHECK_STATUS(datamunge_algebra_taylor_series(g, vx, 0.0, 2, c, &unbound), DATAMUNGE_INVALID_ARGUMENT);
  CHECK(unbound == y);
  datamunge_algebra_ExprNode_release(g);
  CHECK_OK(datamunge_algebra_ExprNode_binary(DATAMUNGE_ALGEBRA_EXPR_POW, x, x, &g));
  CHECK_STATUS(datamunge_algebra_taylor_series(g, vx, 0.5, 2, c, NULL), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "differentiation of a non-constant exponent is not supported");
  CHECK_OK(datamunge_algebra_taylor_series(g, vx, 0.5, 0, c, NULL));
  CHECK(c[0] == pow(0.5, 0.5));
  datamunge_algebra_ExprNode_release(g);

  datamunge_algebra_ExprNode_release(f);
  datamunge_algebra_ExprNode_release(x);
  datamunge_algebra_ExprNode_release(y);
  return check_finish();
}
