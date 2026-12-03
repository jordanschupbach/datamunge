#pragma once

#include <datamunge/algebra/poly_gcd.hpp>
#include <datamunge/algebra/polynomial_roots.h>
#include <datamunge/algebra/polynomial.hpp>
#include <datamunge/algebra/sturm.hpp>
#include <datamunge/base/bridge.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace datamunge::algebra {

/// @brief A complex number, used to report polynomial roots that are not real. Plain
///        re/im fields (no arithmetic operators exposed) matching Polynomial's convention of
///        a member `operator==` over a free one (SWIG's Python backend maps a free
///        `operator==` to a single module-level `__eq__` that collides across every type that
///        defines one).
struct Complex {
    double re{0.0};
    double im{0.0};

    [[nodiscard]] double modulus() const { return std::sqrt(re * re + im * im); }
    [[nodiscard]] bool operator==(const Complex& other) const { return re == other.re && im == other.im; }
    [[nodiscard]] bool operator!=(const Complex& other) const { return !(*this == other); }
};

namespace detail {

// Minimal complex arithmetic for the Durand-Kerner iteration below -- a separate, non-exposed
// type from Complex so no arithmetic operators need to survive into any language binding.
struct Cplx {
    double re{0.0};
    double im{0.0};
};

[[nodiscard]] inline Cplx c_add(Cplx a, Cplx b) { return {a.re + b.re, a.im + b.im}; }
[[nodiscard]] inline Cplx c_sub(Cplx a, Cplx b) { return {a.re - b.re, a.im - b.im}; }
[[nodiscard]] inline Cplx c_mul(Cplx a, Cplx b) { return {a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re}; }
[[nodiscard]] inline Cplx c_div(Cplx a, Cplx b) {
    const double denom = b.re * b.re + b.im * b.im;
    return {(a.re * b.re + a.im * b.im) / denom, (a.im * b.re - a.re * b.im) / denom};
}
[[nodiscard]] inline double c_abs(Cplx a) { return std::sqrt(a.re * a.re + a.im * a.im); }

[[nodiscard]] inline Cplx c_eval(const Polynomial& p, Cplx x) {
    Cplx result{0.0, 0.0};
    for (auto it = p.coefficients().rbegin(); it != p.coefficients().rend(); ++it) {
        result = c_add(c_mul(result, x), Cplx{*it, 0.0});
    }
    return result;
}

} // namespace detail

/// @brief All n = p.degree() complex roots of p (real roots included, with a negligible
///        imaginary part), via the Durand-Kerner (Weierstrass) method: simultaneous
///        fixed-point iteration z_k <- z_k - p(z_k) / prod_{j != k}(z_k - z_j), starting from n
///        points evenly spaced (with a fixed angular offset to avoid real-axis symmetry, which
///        would otherwise stall convergence to any non-real root of a real-coefficient
///        polynomial) around a circle whose radius is a Cauchy bound on root magnitude.
///        Converges quadratically once guesses are close, but -- unlike Sturm's theorem-based
///        real_roots(), which isolates each real root to a provably correct interval before
///        refining it -- this is a general iterative method with no convergence guarantee.
///        For best results p should be square-free (see square_free_factorization()); repeated
///        roots make two of the simultaneous iterates chase the same point, which both slows
///        convergence and risks a near-zero denominator late in the iteration.
/// @throws std::invalid_argument if p has degree 0 (a nonzero constant has no roots; the zero
///         polynomial is degenerate).
[[nodiscard]] inline std::vector<Complex> complex_roots(const Polynomial& p, std::size_t max_iterations = 200,
                                                         double tolerance = 1e-12) {
    datamunge_algebra_Complex* z     = nullptr;
    std::size_t                count = 0;
    base::check(datamunge_algebra_complex_roots(p.coefficients().data(), p.coefficients().size(), max_iterations,
                                                tolerance, &z, &count));
    base::CBuffer<datamunge_algebra_Complex> owned(z);
    std::vector<Complex> roots;
    roots.reserve(count);
    for (std::size_t k = 0; k < count; ++k) roots.push_back(Complex{z[k].re, z[k].im});
    return roots;
}

/// @brief All rational roots of p, via the Rational Root Theorem: every rational root a/b in
///        lowest terms has a dividing the constant term and b dividing the leading coefficient,
///        so trying every such ratio (after first dividing out any factors of x, i.e. any
///        roots at exactly 0) finds every rational root exactly -- a finite, exact search, in
///        contrast to real_roots()'s numeric bisection or complex_roots()'s general iteration.
/// @param tolerance Used both to verify p's coefficients are within `tolerance` of integers
///        (required for the theorem to apply) and to test each candidate ratio's residual.
/// @throws std::invalid_argument if p's coefficients are not within `tolerance` of integers.
[[nodiscard]] inline std::vector<double> rational_roots(const Polynomial& p, double tolerance = 1e-9) {
    double*     r     = nullptr;
    std::size_t count = 0;
    base::check(
        datamunge_algebra_rational_roots(p.coefficients().data(), p.coefficients().size(), tolerance, &r, &count));
    base::CBuffer<double> owned(r);
    return std::vector<double>(r, r + count);
}

} // namespace datamunge::algebra
