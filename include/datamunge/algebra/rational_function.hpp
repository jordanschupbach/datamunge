#pragma once

#include <datamunge/algebra/poly_gcd.hpp>
#include <datamunge/algebra/polynomial.hpp>
#include <datamunge/algebra/rational_function.h>
#include <datamunge/base/bridge.hpp>

#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace datamunge::algebra {

/// @brief A ratio of two polynomials (numerator / denominator), kept automatically reduced by
///        their GCD -- e.g. (x^2-1)/(x-1) simplifies to x+1 -- with the denominator normalized
///        to monic.
class RationalFunction {
 public:
    RationalFunction() : numerator_(0.0), denominator_(1.0) {}

    RationalFunction(Polynomial numerator, Polynomial denominator)
        : numerator_(std::move(numerator)), denominator_(std::move(denominator)) {
        reduce();
    }

    [[nodiscard]] const Polynomial& numerator() const { return numerator_; }
    [[nodiscard]] const Polynomial& denominator() const { return denominator_; }

    /// @throws std::domain_error if x is a pole (denominator evaluates to zero at x).
    [[nodiscard]] double evaluate(double x) const {
        const auto view = c_view();
        double     out  = 0.0;
        base::check(datamunge_algebra_RationalFunction_evaluate(&view, x, &out));
        return out;
    }

    [[nodiscard]] RationalFunction add(const RationalFunction& other) const {
        return RationalFunction(numerator_.multiply(other.denominator_).add(other.numerator_.multiply(denominator_)),
                                 denominator_.multiply(other.denominator_));
    }

    [[nodiscard]] RationalFunction subtract(const RationalFunction& other) const {
        return RationalFunction(numerator_.multiply(other.denominator_).subtract(other.numerator_.multiply(denominator_)),
                                 denominator_.multiply(other.denominator_));
    }

    [[nodiscard]] RationalFunction multiply(const RationalFunction& other) const {
        return RationalFunction(numerator_.multiply(other.numerator_), denominator_.multiply(other.denominator_));
    }

    /// @throws std::invalid_argument if other is the zero rational function.
    [[nodiscard]] RationalFunction divide(const RationalFunction& other) const {
        if (other.numerator_.is_zero()) throw std::invalid_argument("division by a zero rational function");
        return RationalFunction(numerator_.multiply(other.denominator_), denominator_.multiply(other.numerator_));
    }

    [[nodiscard]] std::string to_string() const {
        const auto view = c_view();
        char*      text = nullptr;
        base::check(datamunge_algebra_RationalFunction_to_string(&view, &text));
        base::CBuffer<char> owned(text);
        return std::string(text);
    }

#ifndef SWIG
    /// @brief Render the reduced rational function as a composable C++ Tex fraction.
    ///
    /// A unit denominator is omitted. Otherwise both polynomials are grouped by a frac
    /// command. Serialization preserves the stored reduced coefficients and their domain;
    /// it does not restore excluded points canceled during construction. Uses the polynomial
    /// serializer's sign/number conventions. The result owns its source without math-mode
    /// delimiters. Const calls may run concurrently without changing the rational function.
    /// @param variable Raw nonempty TeX symbol, default "x"; see Polynomial::to_tex().
    /// @param precision Significant decimal digits, default 7; from 1 to double's max_digits10.
    /// @return Owned Tex fragment supporting annotations, display() and inline_math().
    /// @throws std::invalid_argument For an empty variable or unsupported precision.
    /// @par Example
    /// @code
    /// const dm::algebra::RationalFunction r(
    ///     dm::algebra::Polynomial({1, 1}), dm::algebra::Polynomial({-1, 1}));
    /// std::print("{}\n", r.to_tex().display());
    /// @endcode
    /// @par References
    /// - American Mathematical Society, User's Guide for the amsmath Package:
    ///   https://www.latex-project.org/help/documentation/amsldoc.pdf
    /// @see Polynomial::to_tex(), to_string(), Tex
    [[nodiscard]] Tex to_tex(const std::string& variable = "x", int precision = 7) const {
        const auto numerator = numerator_.to_tex(variable, precision);
        if (denominator_.degree() == 0 && denominator_.coefficient(0) == 1.0) return numerator;
        return numerator.frac(denominator_.to_tex(variable, precision));
    }
#endif

 private:
    void reduce() {
        // The C constructor rejects a zero denominator, divides out the gcd and makes the
        // denominator monic.
        datamunge_algebra_RationalFunction r{};
        base::check(datamunge_algebra_RationalFunction_create(numerator_.coefficients().data(),
                                                              numerator_.coefficients().size(),
                                                              denominator_.coefficients().data(),
                                                              denominator_.coefficients().size(), &r));
        struct Release {
            datamunge_algebra_RationalFunction* r;
            ~Release() { datamunge_algebra_RationalFunction_clear(r); }
        } release{&r};
        std::vector<double> num(r.numerator_size), den(r.denominator_size);
        for (std::size_t i = 0; i < num.size(); ++i) num[i] = r.numerator[i];
        for (std::size_t i = 0; i < den.size(); ++i) den[i] = r.denominator[i];
        Polynomial n(std::move(num)), d(std::move(den));
        numerator_   = std::move(n);
        denominator_ = std::move(d);
    }

    /// @brief Non-owning C view of the stored coefficients (never cleared).
    [[nodiscard]] datamunge_algebra_RationalFunction c_view() const {
        return {const_cast<double*>(numerator_.coefficients().data()), numerator_.coefficients().size(),
                const_cast<double*>(denominator_.coefficients().data()), denominator_.coefficients().size()};
    }

    Polynomial numerator_;
    Polynomial denominator_;
};

} // namespace datamunge::algebra
