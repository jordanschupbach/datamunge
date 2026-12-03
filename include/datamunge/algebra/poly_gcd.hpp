#pragma once

#include <datamunge/algebra/poly_gcd.h>
#include <datamunge/algebra/polynomial.hpp>
#include <datamunge/base/bridge.hpp>

#include <algorithm>
#include <cstddef>
#include <utility>
#include <vector>

namespace datamunge::algebra {

/// @brief Monic-normalizes p by dividing through by its leading coefficient (no-op on the zero
///        polynomial).
[[nodiscard]] inline Polynomial monic(const Polynomial& p) {
    const auto& c = p.coefficients();
    std::vector<double> out(c.size());
    out.resize(datamunge_algebra_monic(c.data(), c.size(), out.data()));
    return Polynomial(std::move(out));
}

namespace detail {

/// @brief True when every coefficient of `r` is negligible relative to `scale_reference`'s
///        largest-magnitude coefficient. The classical Euclidean algorithm's termination test
///        (`remainder.is_zero()`) assumes a remainder that is mathematically zero comes back
///        as *exactly* zero -- true over an exact field, but not over doubles: a genuine
///        (e.g. repeated) common factor can leave a remainder like 1.78e-15 instead of 0.0,
///        which Polynomial::is_zero()'s exact-equality check treats as a nonzero polynomial,
///        making the Euclidean algorithm take one more spurious step and converge on a
///        meaningless near-zero-constant "GCD" instead of the true, higher-degree one. Treating
///        such a remainder as zero (this function) fixes that without weakening
///        Polynomial::is_zero() itself, which is used elsewhere for genuine exact-zero checks
///        (e.g. rejecting division by the zero polynomial).
[[nodiscard]] inline bool is_negligible_remainder(const Polynomial& r, const Polynomial& scale_reference,
                                                   double relative_tolerance = 1e-9) {
    const auto& cr = r.coefficients();
    const auto& cs = scale_reference.coefficients();
    return datamunge_algebra_poly_is_negligible_remainder(cr.data(), cr.size(), cs.data(), cs.size(),
                                                          relative_tolerance);
}

} // namespace detail

/// @brief GCD of two polynomials via the classical Euclidean algorithm (repeated
///        divmod-and-swap), returned monic.
[[nodiscard]] inline Polynomial poly_gcd(Polynomial a, Polynomial b) {
    const auto& ca = a.coefficients();
    const auto& cb = b.coefficients();
    std::vector<double> out(std::max(ca.size(), cb.size()));
    std::size_t n = 0;
    base::check(datamunge_algebra_poly_gcd(ca.data(), ca.size(), cb.data(), cb.size(), out.data(), &n));
    out.resize(n);
    return Polynomial(std::move(out));
}

/// @brief Result of the extended Euclidean algorithm on two polynomials: `gcd`, plus the
///        Bezout coefficients `s`/`t` such that `s.multiply(a).add(t.multiply(b)) == gcd`.
struct PolyExtendedGcdResult {
    Polynomial gcd;
    Polynomial s;
    Polynomial t;
};

/// @brief Extended Euclidean algorithm: computes gcd(a, b) along with Bezout coefficients s, t
///        satisfying `s*a + t*b == gcd`. `gcd` is returned monic (s and t are scaled to match).
[[nodiscard]] inline PolyExtendedGcdResult poly_extended_gcd(const Polynomial& a, const Polynomial& b) {
    const auto& ca = a.coefficients();
    const auto& cb = b.coefficients();
    datamunge_algebra_PolyExtendedGcdResult c{};
    base::check(datamunge_algebra_poly_extended_gcd(ca.data(), ca.size(), cb.data(), cb.size(), &c));
    struct Release {
        datamunge_algebra_PolyExtendedGcdResult* c;
        ~Release() { datamunge_algebra_PolyExtendedGcdResult_free(c); }
    } release{&c};
    return {Polynomial(std::vector<double>(c.gcd, c.gcd + c.gcd_size)),
            Polynomial(std::vector<double>(c.s, c.s + c.s_size)),
            Polynomial(std::vector<double>(c.t, c.t + c.t_size))};
}

/// @brief GCD via a pseudo-remainder sequence: like poly_gcd(), but each step scales the
///        dividend by lc(divisor)^(degree gap + 1) before dividing (pseudo-division), the
///        classical technique subresultant-PRS algorithms are built on. This is the basic
///        (unscaled) variant -- it avoids the fraction-heavy divisions plain Euclidean division
///        would need over an exact (e.g. integer) coefficient field, but does not add the
///        further subresultant coefficient-growth control a full implementation would. Over
///        doubles it is numerically a different (and typically larger-magnitude-intermediate)
///        path to the same monic result as poly_gcd().
[[nodiscard]] inline Polynomial poly_gcd_pseudo_remainder_sequence(Polynomial a, Polynomial b) {
    const auto& ca = a.coefficients();
    const auto& cb = b.coefficients();
    std::vector<double> out(std::max(ca.size(), cb.size()));
    std::size_t n = 0;
    base::check(datamunge_algebra_poly_gcd_pseudo_remainder_sequence(ca.data(), ca.size(), cb.data(), cb.size(),
                                                                     out.data(), &n));
    out.resize(n);
    return Polynomial(std::move(out));
}

} // namespace datamunge::algebra
