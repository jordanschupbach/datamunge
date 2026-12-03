#pragma once

#include <datamunge/algebra/monomial_order.h>

#include <cstddef>
#include <vector>

namespace datamunge::algebra {

/// @brief Monomial orderings supported for multivariate polynomial leading-term selection.
///        Lex: pure lexicographic (variable 0 dominates). Grlex: total degree first, then
///        lexicographic to break ties. Grevlex: total degree first, then REVERSE
///        lexicographic (smallest trailing-variable exponent wins) to break ties -- the usual
///        default for Groebner basis computations since it tends to keep intermediate
///        polynomials smaller than Grlex.
enum class MonomialOrder { Lex, Grlex, Grevlex };

namespace detail {

[[nodiscard]] inline int total_degree(const std::vector<int>& exponents) {
    return datamunge_algebra_total_degree(exponents.data(), exponents.size());
}

/// @brief Returns -1, 0, or 1 as monomial `a` is smaller, equal to, or larger than `b` under
///        `order`. `a` and `b` must have the same length.
[[nodiscard]] inline int compare_monomials(const std::vector<int>& a, const std::vector<int>& b, MonomialOrder order) {
    return datamunge_algebra_compare_monomials(a.data(), b.data(), a.size(),
                                               static_cast<datamunge_algebra_MonomialOrder>(order));
}

} // namespace detail

} // namespace datamunge::algebra
