#pragma once

#include <datamunge/algebra/polynomial.h>
#include <datamunge/algebra/tex.hpp>
#include <datamunge/base/alloc.h>
#include <datamunge/base/bridge.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace datamunge::algebra {

/// @brief Dense univariate polynomial over the reals, stored as coefficients in ascending
///        degree order (coefficients()[i] is the coefficient of x^i). Always kept trimmed --
///        no trailing (highest-degree) zero coefficients, except for the zero polynomial itself,
///        which is stored as the single coefficient {0.0}.
class Polynomial {
 public:
    Polynomial() : coeffs_{0.0} {}
    explicit Polynomial(double constant) : coeffs_{constant} { trim(); }
    explicit Polynomial(std::vector<double> coeffs) : coeffs_(std::move(coeffs)) {
        if (coeffs_.empty()) coeffs_.push_back(0.0);
        trim();
    }

    /// @brief Degree of the polynomial; the zero polynomial has degree 0 (there is no
    ///        universally-agreed convention for its "true" degree of -infinity, and 0 keeps
    ///        every coefficient()/loop bound in this module well-defined).
    [[nodiscard]] int degree() const { return static_cast<int>(coeffs_.size()) - 1; }

    [[nodiscard]] bool is_zero() const { return coeffs_.size() == 1 && coeffs_[0] == 0.0; }

    /// @brief Coefficient of x^i; 0.0 for any i outside [0, degree()] (including negative i).
    [[nodiscard]] double coefficient(int i) const {
        if (i < 0 || static_cast<std::size_t>(i) >= coeffs_.size()) return 0.0;
        return coeffs_[static_cast<std::size_t>(i)];
    }

    [[nodiscard]] const std::vector<double>& coefficients() const { return coeffs_; }

    /// @brief Evaluates the polynomial at x via Horner's method.
    [[nodiscard]] double evaluate(double x) const {
        return datamunge_algebra_polynomial_evaluate(coeffs_.data(), coeffs_.size(), x);
    }

    [[nodiscard]] Polynomial derivative() const {
        std::vector<double> d(std::max<std::size_t>(coeffs_.size() - 1, 1));
        d.resize(datamunge_algebra_polynomial_derivative(coeffs_.data(), coeffs_.size(), d.data()));
        return Polynomial(std::move(d));
    }

    /// @brief The antiderivative with zero constant term (i.e. integral from 0 to x, as a
    ///        polynomial in x).
    [[nodiscard]] Polynomial antiderivative() const {
        std::vector<double> a(coeffs_.size() + 1);
        a.resize(datamunge_algebra_polynomial_antiderivative(coeffs_.data(), coeffs_.size(), a.data()));
        return Polynomial(std::move(a));
    }

    [[nodiscard]] Polynomial add(const Polynomial& other) const {
        std::vector<double> r(std::max(coeffs_.size(), other.coeffs_.size()));
        r.resize(datamunge_algebra_polynomial_add(coeffs_.data(), coeffs_.size(), other.coeffs_.data(),
                                                  other.coeffs_.size(), false, r.data()));
        return Polynomial(std::move(r));
    }

    [[nodiscard]] Polynomial subtract(const Polynomial& other) const {
        std::vector<double> r(std::max(coeffs_.size(), other.coeffs_.size()));
        r.resize(datamunge_algebra_polynomial_add(coeffs_.data(), coeffs_.size(), other.coeffs_.data(),
                                                  other.coeffs_.size(), true, r.data()));
        return Polynomial(std::move(r));
    }

    [[nodiscard]] Polynomial multiply(const Polynomial& other) const {
        std::vector<double> r(coeffs_.size() + other.coeffs_.size() - 1);
        r.resize(datamunge_algebra_polynomial_multiply(coeffs_.data(), coeffs_.size(), other.coeffs_.data(),
                                                       other.coeffs_.size(), r.data()));
        return Polynomial(std::move(r));
    }

    [[nodiscard]] Polynomial scale(double factor) const {
        std::vector<double> r(coeffs_.size());
        r.resize(datamunge_algebra_polynomial_scale(coeffs_.data(), coeffs_.size(), factor, r.data()));
        return Polynomial(std::move(r));
    }

    [[nodiscard]] Polynomial negate() const {
        std::vector<double> r(coeffs_.size());
        r.resize(datamunge_algebra_polynomial_negate(coeffs_.data(), coeffs_.size(), r.data()));
        return Polynomial(std::move(r));
    }

    /// @brief Polynomial long division: returns {quotient, remainder} such that
    ///        `*this == quotient.multiply(divisor).add(remainder)` and
    ///        `remainder.degree() < divisor.degree()` (or remainder is zero).
    /// @throws std::invalid_argument if divisor is the zero polynomial.
    [[nodiscard]] std::pair<Polynomial, Polynomial> divmod(const Polynomial& divisor) const {
        std::vector<double> quotient(coeffs_.size()), remainder(coeffs_.size());
        std::size_t qn = 0, rn = 0;
        base::check(datamunge_algebra_polynomial_divmod(coeffs_.data(), coeffs_.size(), divisor.coeffs_.data(),
                                                        divisor.coeffs_.size(), quotient.data(), &qn,
                                                        remainder.data(), &rn));
        quotient.resize(qn);
        remainder.resize(rn);
        return {Polynomial(std::move(quotient)), Polynomial(std::move(remainder))};
    }

    [[nodiscard]] std::string to_string() const {
        char* text = nullptr;
        base::check(datamunge_algebra_polynomial_to_string(coeffs_.data(), coeffs_.size(), &text));
        std::string out(text);
        datamunge_free(text);
        return out;
    }

#ifndef SWIG
    /// @brief Render this polynomial in descending powers as a composable C++ Tex value.
    ///
    /// Omits zero terms and unit coefficients of nonconstant terms, groups powers, and
    /// prints conventional signs. Coefficients use locale-independent decimal/scientific
    /// notation; infinity and NaN have explicit math commands. Returns owned source without
    /// math-mode delimiters, leaving coefficients unchanged. Serialization may run concurrently.
    /// @param variable Raw TeX symbol for the formal variable, default "x"; e.g. "h" or
    ///                 "\\theta". Must not be empty; supply one math atom rather than a sum.
    /// @param precision Significant decimal digits, default 7; from 1 to double's max_digits10.
    /// @return Owned Tex fragment supporting annotations, display() and inline_math().
    /// @throws std::invalid_argument For an empty variable or unsupported precision.
    /// @par Example
    /// @code
    /// const dm::algebra::Polynomial p({-1, 0, 1});
    /// std::print("{}\n", p.to_tex().display());
    /// std::print("{}\n", p.to_tex("h").underbrace("p(h)"));
    /// @endcode
    /// @par References
    /// - American Mathematical Society, User's Guide for the amsmath Package:
    ///   https://www.latex-project.org/help/documentation/amsldoc.pdf
    /// @see to_string(), Tex, Expr::to_tex()
    [[nodiscard]] Tex to_tex(const std::string& variable = "x", int precision = 7) const {
        return Tex(detail::polynomial_tex(coeffs_, variable, precision));
    }
#endif

    /// @brief Member (not free-function) equality, matching Point2D's convention -- SWIG maps
    ///        a free `operator==` to a single module-level `__eq__` in the Python backend,
    ///        which collides across every type that defines one (e.g. image::Pixel's), while
    ///        a member operator becomes a per-class `__eq__` with no such collision.
    [[nodiscard]] bool operator==(const Polynomial& other) const { return coeffs_ == other.coeffs_; }
    [[nodiscard]] bool operator!=(const Polynomial& other) const { return !(*this == other); }

 private:
    void trim() {
        coeffs_.resize(datamunge_algebra_polynomial_trim(coeffs_.data(), coeffs_.size()));
    }

    std::vector<double> coeffs_;
};

/// @brief The quotient from a.divmod(b) -- a binding-friendly alternative to divmod() itself,
///        which returns a std::pair<Polynomial, Polynomial> that this codebase avoids exposing
///        directly to SWIG bindings (matching the vector-returning-alternative pattern used
///        elsewhere for similarly pair/map-shaped C++ APIs).
[[nodiscard]] inline Polynomial poly_quotient(const Polynomial& a, const Polynomial& b) { return a.divmod(b).first; }

/// @brief The remainder from a.divmod(b); see poly_quotient() for why this exists alongside
///        the pair-returning divmod() method.
[[nodiscard]] inline Polynomial poly_remainder(const Polynomial& a, const Polynomial& b) { return a.divmod(b).second; }

} // namespace datamunge::algebra
