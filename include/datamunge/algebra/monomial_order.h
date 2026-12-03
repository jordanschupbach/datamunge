/** @file monomial_order.h
 *  @brief Monomial orderings (lex, grlex, grevlex) and exponent-vector comparison for
 *         multivariate polynomial leading-term selection.
 *
 *  A monomial is an exponent vector of @c int, one entry per variable.
 *
 *  C++: datamunge/algebra/monomial_order.hpp wraps this API (datamunge::algebra::MonomialOrder,
 *  datamunge::algebra::detail::total_degree and compare_monomials).
 */
#ifndef DATAMUNGE_ALGEBRA_MONOMIAL_ORDER_H
#define DATAMUNGE_ALGEBRA_MONOMIAL_ORDER_H

#include <datamunge/base/export.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Monomial orderings supported for multivariate polynomial leading-term selection. */
typedef enum datamunge_algebra_MonomialOrder {
  DATAMUNGE_ALGEBRA_MONOMIAL_ORDER_LEX = 0,    /**< Pure lexicographic (variable 0 dominates). */
  DATAMUNGE_ALGEBRA_MONOMIAL_ORDER_GRLEX = 1,  /**< Total degree first, then lexicographic. */
  DATAMUNGE_ALGEBRA_MONOMIAL_ORDER_GREVLEX = 2 /**< Total degree first, then reverse lexicographic. */
} datamunge_algebra_MonomialOrder;

/** @brief Sum of the @p n exponents in @p exponents (0 when @p n is 0). */
DATAMUNGE_C_API int datamunge_algebra_total_degree(const int* exponents, size_t n);

/** @brief Returns -1, 0 or 1 as monomial @p a is smaller than, equal to or larger than @p b
 *         under @p order. Both hold @p n exponents.
 *
 *  Grevlex breaks total-degree ties from the last variable backward: a LARGER trailing
 *  exponent means a SMALLER monomial. Cannot fail. */
DATAMUNGE_C_API int datamunge_algebra_compare_monomials(const int* a, const int* b, size_t n,
                                                        datamunge_algebra_MonomialOrder order);

DATAMUNGE_C_END

#endif /* DATAMUNGE_ALGEBRA_MONOMIAL_ORDER_H */
