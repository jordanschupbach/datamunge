/** @file monomial_order.c
 *  @brief Total degree and lex/grlex/grevlex comparison of exponent vectors. */
#include <datamunge/algebra/monomial_order.h>

int datamunge_algebra_total_degree(const int* exponents, size_t n) {
  int sum = 0;
  for (size_t i = 0; i < n; ++i) sum += exponents[i];
  return sum;
}

int datamunge_algebra_compare_monomials(const int* a, const int* b, size_t n,
                                        datamunge_algebra_MonomialOrder order) {
  if (order == DATAMUNGE_ALGEBRA_MONOMIAL_ORDER_LEX) {
    for (size_t i = 0; i < n; ++i)
      if (a[i] != b[i]) return a[i] < b[i] ? -1 : 1;
    return 0;
  }

  const int da = datamunge_algebra_total_degree(a, n);
  const int db = datamunge_algebra_total_degree(b, n);
  if (da != db) return da < db ? -1 : 1;

  if (order == DATAMUNGE_ALGEBRA_MONOMIAL_ORDER_GRLEX) {
    for (size_t i = 0; i < n; ++i)
      if (a[i] != b[i]) return a[i] < b[i] ? -1 : 1;
    return 0;
  }

  /* Grevlex: compare from the last variable backward; a LARGER trailing exponent means a
     SMALLER monomial under this tie-break. */
  for (size_t i = n; i-- > 0;) {
    if (a[i] != b[i]) return a[i] > b[i] ? -1 : 1;
  }
  return 0;
}
