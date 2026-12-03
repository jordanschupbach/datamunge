/** @file groebner_test.c
 *  @brief C tests for Buchberger's algorithm (datamunge/algebra/groebner.h). */
#include <datamunge/algebra/groebner.h>

#include "../check.h"

/** @brief Builds a polynomial from terms (aborting the check on failure).  @return It. */
static datamunge_algebra_MultivariatePolynomial make(int n, const int* e, const double* c, size_t k) {
  datamunge_algebra_MultivariatePolynomial p;
  CHECK_OK(datamunge_algebra_multivariate_polynomial_from_terms(n, e, c, k, &p));
  return p;
}

int main(void) {
  /* f = x^2 - y, g = x y - 1 over (x, y), lex. */
  const int ef[4] = {2, 0, 0, 1};
  const double cf[2] = {1.0, -1.0};
  const int eg[4] = {1, 1, 0, 0};
  const double cg[2] = {1.0, -1.0};
  datamunge_algebra_MultivariatePolynomial gens[3];
  gens[0] = make(2, ef, cf, 2);
  gens[1] = make(2, NULL, NULL, 0); /* zero generator is dropped */
  gens[2] = make(2, eg, cg, 2);

  datamunge_algebra_MultivariatePolynomial s;
  CHECK_OK(datamunge_algebra_groebner_s_polynomial(&gens[0], &gens[2], DATAMUNGE_ALGEBRA_MONOMIAL_ORDER_LEX, &s));
  /* y f - x g = -y^2 + x */
  CHECK(s.num_terms == 2);
  datamunge_algebra_MultivariatePolynomial_free(&s);
  CHECK_STATUS(datamunge_algebra_groebner_s_polynomial(&gens[1], &gens[0], DATAMUNGE_ALGEBRA_MONOMIAL_ORDER_LEX, &s),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "the zero polynomial has no leading term");

  datamunge_algebra_MultivariatePolynomial* basis = NULL;
  size_t count = 0;
  CHECK_OK(datamunge_algebra_groebner_basis(gens, 3, DATAMUNGE_ALGEBRA_MONOMIAL_ORDER_LEX, &basis, &count));
  CHECK(count >= 3 && basis[0].num_terms == 2 && basis[1].num_terms == 2);
  /* Every generator reduces to zero modulo the basis. */
  for (size_t i = 0; i < 3; ++i) {
    datamunge_algebra_MultivariatePolynomial r;
    CHECK_OK(datamunge_algebra_multivariate_reduce(&gens[i], basis, count, DATAMUNGE_ALGEBRA_MONOMIAL_ORDER_LEX, &r));
    CHECK(r.num_terms == 0 && r.num_variables == 2);
    datamunge_algebra_MultivariatePolynomial_free(&r);
  }
  datamunge_algebra_groebner_basis_free(basis, count);
  datamunge_algebra_groebner_basis_free(NULL, 0);

  /* x^3 mod (x^2 - y) = x y. */
  const int ex3[2] = {3, 0};
  const double one[1] = {1.0};
  datamunge_algebra_MultivariatePolynomial x3 = make(2, ex3, one, 1), r;
  CHECK_OK(datamunge_algebra_multivariate_reduce(&x3, gens, 1, DATAMUNGE_ALGEBRA_MONOMIAL_ORDER_LEX, &r));
  CHECK(r.num_terms == 1 && r.exponents[0] == 1 && r.exponents[1] == 1 && r.coefficients[0] == 1.0);
  datamunge_algebra_MultivariatePolynomial_free(&r);
  datamunge_algebra_MultivariatePolynomial other = make(3, NULL, NULL, 0);
  const int e3[3] = {1, 0, 0};
  datamunge_algebra_MultivariatePolynomial_free(&other);
  other = make(3, e3, one, 1);
  CHECK_STATUS(datamunge_algebra_multivariate_reduce(&x3, &other, 1, DATAMUNGE_ALGEBRA_MONOMIAL_ORDER_LEX, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "polynomials must have the same number of variables");
  datamunge_algebra_MultivariatePolynomial_free(&other);
  datamunge_algebra_MultivariatePolynomial_free(&x3);
  for (size_t i = 0; i < 3; ++i) datamunge_algebra_MultivariatePolynomial_free(&gens[i]);
  return check_finish();
}
