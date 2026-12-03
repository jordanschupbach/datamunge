/** @file monomial_order_test.c
 *  @brief C tests for datamunge/algebra/monomial_order.h. */
#include <datamunge/algebra/monomial_order.h>

#include "../check.h"

int main(void) {
  const int a[3] = {1, 2, 0}; /* x y^2 */
  const int b[3] = {2, 0, 1}; /* x^2 z */
  const int c[3] = {0, 3, 0}; /* y^3 */
  const int d[3] = {0, 0, 4}; /* z^4 */

  CHECK(datamunge_algebra_total_degree(a, 3) == 3);
  CHECK(datamunge_algebra_total_degree(d, 3) == 4);
  CHECK(datamunge_algebra_total_degree(NULL, 0) == 0);

  /* Lex: variable 0 dominates. */
  CHECK(datamunge_algebra_compare_monomials(a, b, 3, DATAMUNGE_ALGEBRA_MONOMIAL_ORDER_LEX) == -1);
  CHECK(datamunge_algebra_compare_monomials(b, a, 3, DATAMUNGE_ALGEBRA_MONOMIAL_ORDER_LEX) == 1);
  CHECK(datamunge_algebra_compare_monomials(d, a, 3, DATAMUNGE_ALGEBRA_MONOMIAL_ORDER_LEX) == -1);
  CHECK(datamunge_algebra_compare_monomials(a, a, 3, DATAMUNGE_ALGEBRA_MONOMIAL_ORDER_LEX) == 0);

  /* Grlex: degree first, then lex. */
  CHECK(datamunge_algebra_compare_monomials(d, a, 3, DATAMUNGE_ALGEBRA_MONOMIAL_ORDER_GRLEX) == 1);
  CHECK(datamunge_algebra_compare_monomials(a, b, 3, DATAMUNGE_ALGEBRA_MONOMIAL_ORDER_GRLEX) == -1);
  CHECK(datamunge_algebra_compare_monomials(c, a, 3, DATAMUNGE_ALGEBRA_MONOMIAL_ORDER_GRLEX) == -1);

  /* Grevlex: degree first, then the smaller trailing exponent wins: x y^2 > x^2 z. */
  CHECK(datamunge_algebra_compare_monomials(a, b, 3, DATAMUNGE_ALGEBRA_MONOMIAL_ORDER_GREVLEX) == 1);
  CHECK(datamunge_algebra_compare_monomials(b, a, 3, DATAMUNGE_ALGEBRA_MONOMIAL_ORDER_GREVLEX) == -1);
  CHECK(datamunge_algebra_compare_monomials(c, a, 3, DATAMUNGE_ALGEBRA_MONOMIAL_ORDER_GREVLEX) == -1); /* larger y exponent loses */
  CHECK(datamunge_algebra_compare_monomials(d, c, 3, DATAMUNGE_ALGEBRA_MONOMIAL_ORDER_GREVLEX) == 1);
  CHECK(datamunge_algebra_compare_monomials(a, a, 3, DATAMUNGE_ALGEBRA_MONOMIAL_ORDER_GREVLEX) == 0);
  CHECK(datamunge_algebra_compare_monomials(NULL, NULL, 0, DATAMUNGE_ALGEBRA_MONOMIAL_ORDER_GREVLEX) == 0);

  return check_finish();
}
