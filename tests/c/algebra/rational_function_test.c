/* C tests for algebra/rational_function.h. */
#include <datamunge/algebra/rational_function.h>
#include <datamunge/base/alloc.h>

#include "../check.h"

int main(void) {
  /* (x^2 - 1) / (2x - 2) reduces to (0.5x + 0.5) / 1 after dividing (x - 1) and making den monic. */
  const double num[3] = {-1, 0, 1};
  const double den[2] = {-2, 2};
  const double one[1] = {1};
  const double xden[2] = {0, 1};
  const double zero[1] = {0};
  datamunge_algebra_RationalFunction f = {0}, g = {0}, h = {0};
  double v;
  char* s = NULL;

  CHECK_OK(datamunge_algebra_RationalFunction_create(num, 3, den, 2, &f));
  CHECK(f.denominator_size == 1 && f.denominator[0] == 1.0);
  CHECK(f.numerator_size == 2);
  CHECK_NEAR(f.numerator[0], 0.5, 1e-12);
  CHECK_NEAR(f.numerator[1], 0.5, 1e-12);
  CHECK_OK(datamunge_algebra_RationalFunction_evaluate(&f, 3.0, &v));
  CHECK_NEAR(v, 2.0, 1e-12);

  CHECK_OK(datamunge_algebra_RationalFunction_create(one, 1, xden, 2, &g)); /* 1 / x */
  CHECK_STATUS(datamunge_algebra_RationalFunction_evaluate(&g, 0.0, &v), DATAMUNGE_DOMAIN_ERROR);
  CHECK_STR(datamunge_last_error(), "rational function has a pole at x");
  CHECK_OK(datamunge_algebra_RationalFunction_to_string(&g, &s));
  CHECK(s != NULL && s[0] == '(' && strstr(s, ") / (") != NULL);
  datamunge_free(s);

  CHECK_OK(datamunge_algebra_RationalFunction_multiply(&g, &g, &h)); /* 1 / x^2 */
  CHECK(h.numerator_size == 1 && h.denominator_size == 3);
  CHECK_OK(datamunge_algebra_RationalFunction_evaluate(&h, 2.0, &v));
  CHECK_NEAR(v, 0.25, 1e-15);
  datamunge_algebra_RationalFunction_clear(&h);
  CHECK_OK(datamunge_algebra_RationalFunction_subtract(&g, &g, &h));
  CHECK(h.numerator_size == 1 && h.numerator[0] == 0.0);
  datamunge_algebra_RationalFunction_clear(&h);
  CHECK_OK(datamunge_algebra_RationalFunction_add(&f, &g, &h));
  CHECK_OK(datamunge_algebra_RationalFunction_evaluate(&h, 1.0, &v));
  CHECK_NEAR(v, 2.0, 1e-12);
  datamunge_algebra_RationalFunction_clear(&h);
  CHECK_OK(datamunge_algebra_RationalFunction_divide(&f, &g, &h)); /* x (0.5x + 0.5) */
  CHECK_OK(datamunge_algebra_RationalFunction_evaluate(&h, 2.0, &v));
  CHECK_NEAR(v, 3.0, 1e-12);
  datamunge_algebra_RationalFunction_clear(&h);

  CHECK_STATUS(datamunge_algebra_RationalFunction_create(one, 1, zero, 1, &h), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "denominator must be nonzero");
  CHECK_OK(datamunge_algebra_RationalFunction_create(zero, 1, one, 1, &h));
  CHECK_STATUS(datamunge_algebra_RationalFunction_divide(&f, &h, &g), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "division by a zero rational function");
  datamunge_algebra_RationalFunction_clear(&f);
  datamunge_algebra_RationalFunction_clear(&g);
  datamunge_algebra_RationalFunction_clear(&h);
  datamunge_algebra_RationalFunction_clear(NULL);
  return check_finish();
}
