#pragma once

#include <datamunge/algebra/descartes.h>
#include <datamunge/algebra/polynomial.hpp>

namespace datamunge::algebra {

/// @brief Descartes' rule of signs: the number of sign changes in p's coefficient sequence
///        (highest to lowest degree, skipping zero coefficients) -- an upper bound on the
///        number of positive real roots of p (counted with multiplicity); the true count
///        differs from this bound by a nonnegative even number.
[[nodiscard]] inline int descartes_sign_changes(const Polynomial& p) {
    const auto& c = p.coefficients();
    return datamunge_algebra_descartes_sign_changes(c.data(), c.size());
}

/// @brief Upper bound on the number of NEGATIVE real roots of p, via Descartes' rule applied
///        to p(-x) (same even-gap caveat as descartes_sign_changes()).
[[nodiscard]] inline int descartes_negative_root_bound(const Polynomial& p) {
    const auto& c = p.coefficients();
    return datamunge_algebra_descartes_negative_root_bound(c.data(), c.size());
}

} // namespace datamunge::algebra
