/* C tests for algebra/multivariate_polynomial.h. */
#include <datamunge/algebra/multivariate_polynomial.h>
#include <datamunge/base/alloc.h>

#include "../check.h"

int main(void) {
  /* 2 x0^2 + 3 x1 - 1, with a duplicate x1 term and a cancelling x0 x1 pair */
  const int e[] = {2, 0, 0, 1, 0, 0, 0, 1, 1, 1, 1, 1};
  const double c[] = {2, 1, -1, 2, 4, -4};
  datamunge_algebra_MultivariatePolynomial p;
  CHECK_OK(datamunge_algebra_multivariate_polynomial_from_terms(2, e, c, 6, &p));
  CHECK(p.num_terms == 3 && p.num_variables == 2);
  /* lexicographic storage: (0,0), (0,1), (2,0) */
  CHECK(p.exponents[0] == 0 && p.exponents[1] == 0 && p.exponents[3] == 1 && p.exponents[4] == 2);
  CHECK(p.coefficients[0] == -1 && p.coefficients[1] == 3 && p.coefficients[2] == 2);
  double v = 0;
  const double pt[] = {2, 3};
  CHECK_OK(datamunge_algebra_multivariate_polynomial_evaluate(&p, pt, 2, &v));
  CHECK(v == 16);
  CHECK_STATUS(datamunge_algebra_multivariate_polynomial_evaluate(&p, pt, 1, &v), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "point must have num_variables entries");
  char* text = NULL;
  CHECK_OK(datamunge_algebra_multivariate_polynomial_to_string(&p, &text));
  CHECK_STR(text, "2x0^2 + 3x1 - 1");
  datamunge_free(text);
  size_t lead = 0;
  CHECK_OK(datamunge_algebra_multivariate_polynomial_leading_term(&p, DATAMUNGE_ALGEBRA_MONOMIAL_ORDER_LEX, &lead));
  CHECK(lead == 2);

  datamunge_algebra_MultivariatePolynomial q, r;
  CHECK_OK(datamunge_algebra_multivariate_polynomial_subtract(&p, &p, &r));
  CHECK(r.num_terms == 0);
  CHECK_OK(datamunge_algebra_multivariate_polynomial_to_string(&r, &text));
  CHECK_STR(text, "0");
  datamunge_free(text);
  CHECK_STATUS(datamunge_algebra_multivariate_polynomial_leading_term(&r, DATAMUNGE_ALGEBRA_MONOMIAL_ORDER_LEX, &lead),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "the zero polynomial has no leading term");
  datamunge_algebra_MultivariatePolynomial_free(&r);
  /* (x0 + 1)(x0 - 1) = x0^2 - 1 */
  const int le[] = {1, 0, 0, 0};
  const double plus[] = {1, 1}, minus[] = {1, -1};
  datamunge_algebra_MultivariatePolynomial a, b;
  CHECK_OK(datamunge_algebra_multivariate_polynomial_from_terms(2, le, plus, 2, &a));
  CHECK_OK(datamunge_algebra_multivariate_polynomial_from_terms(2, le, minus, 2, &b));
  CHECK_OK(datamunge_algebra_multivariate_polynomial_multiply(&a, &b, &q));
  CHECK_OK(datamunge_algebra_multivariate_polynomial_to_string(&q, &text));
  CHECK_STR(text, "x0^2 - 1");
  datamunge_free(text);
  CHECK_OK(datamunge_algebra_multivariate_polynomial_add(&a, &b, &r));
  CHECK(r.num_terms == 1 && r.coefficients[0] == 2);
  datamunge_algebra_MultivariatePolynomial_free(&r);
  CHECK_OK(datamunge_algebra_multivariate_polynomial_scale(&q, 0.5, &r));
  CHECK(r.num_terms == 2 && r.coefficients[0] == -0.5);
  datamunge_algebra_MultivariatePolynomial_free(&r);
  CHECK_OK(datamunge_algebra_multivariate_polynomial_scale(&q, 0, &r));
  CHECK(r.num_terms == 0);
  datamunge_algebra_MultivariatePolynomial_free(&r);

  datamunge_algebra_MultivariatePolynomial one;
  CHECK_OK(datamunge_algebra_multivariate_polynomial_from_terms(1, NULL, NULL, 0, &one));
  CHECK_STATUS(datamunge_algebra_multivariate_polynomial_add(&a, &one, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "polynomials must have the same number of variables");
  CHECK_STATUS(datamunge_algebra_multivariate_polynomial_from_terms(-1, NULL, NULL, 0, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "num_variables must be nonnegative");
  datamunge_algebra_MultivariatePolynomial_free(&one);
  datamunge_algebra_MultivariatePolynomial_free(&a);
  datamunge_algebra_MultivariatePolynomial_free(&b);
  datamunge_algebra_MultivariatePolynomial_free(&q);
  datamunge_algebra_MultivariatePolynomial_free(&p);
  datamunge_algebra_MultivariatePolynomial_free(NULL);
  return check_finish();
}
