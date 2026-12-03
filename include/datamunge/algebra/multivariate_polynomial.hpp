#pragma once

#include <datamunge/algebra/monomial_order.hpp>
#include <datamunge/algebra/multivariate_polynomial.h>
#include <datamunge/base/bridge.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace datamunge::algebra {

/// @brief Sparse multivariate polynomial over the reals in a fixed number of variables (x0,
///        x1, ...), stored internally as a map from exponent vector to coefficient. Exposed to
///        bindings via parallel arrays (exponents()/coefficients()) rather than the internal
///        map, matching this module's std::map-avoidance convention for SWIG-facing types.
class MultivariatePolynomial {
 public:
    MultivariatePolynomial() : num_variables_(0) {}

    explicit MultivariatePolynomial(int num_variables) : num_variables_(num_variables) {
        adopt_checked(num_variables, nullptr, nullptr, 0);
    }

    /// @param num_variables Number of variables every exponent vector must have.
    /// @param exponents One entry per term; each inner vector has length num_variables.
    /// @param coefficients Parallel to exponents; terms with equal exponent vectors are
    ///        summed, and any resulting zero coefficient is dropped.
    MultivariatePolynomial(int num_variables, const std::vector<std::vector<int>>& exponents,
                            const std::vector<double>& coefficients)
        : num_variables_(num_variables) {
        std::vector<int> flat;
        if (num_variables >= 0) {
            if (exponents.size() != coefficients.size())
                throw std::invalid_argument("exponents/coefficients must be the same size");
            for (const auto& exponent : exponents)
                if (static_cast<int>(exponent.size()) != num_variables)
                    throw std::invalid_argument("every exponent vector must have length num_variables");
            flat.reserve(exponents.size() * static_cast<std::size_t>(num_variables));
            for (const auto& exponent : exponents) flat.insert(flat.end(), exponent.begin(), exponent.end());
        }
        adopt_checked(num_variables, flat.data(), coefficients.data(), exponents.size());
    }

    [[nodiscard]] int num_variables() const { return num_variables_; }
    [[nodiscard]] int num_terms() const { return static_cast<int>(coefficients_.size()); }
    [[nodiscard]] bool is_zero() const { return coefficients_.empty(); }

    [[nodiscard]] std::vector<std::vector<int>> exponents() const {
        std::vector<std::vector<int>> result;
        result.reserve(coefficients_.size());
        for (std::size_t t = 0; t < coefficients_.size(); ++t) result.push_back(row(t));
        return result;
    }

    [[nodiscard]] std::vector<double> coefficients() const { return coefficients_; }

    [[nodiscard]] double evaluate(const std::vector<double>& point) const {
        const auto c = view();
        double total = 0.0;
        base::check(datamunge_algebra_multivariate_polynomial_evaluate(&c, point.data(), point.size(), &total));
        return total;
    }

    [[nodiscard]] MultivariatePolynomial add(const MultivariatePolynomial& other) const {
        const auto a = view(), b = other.view();
        datamunge_algebra_MultivariatePolynomial c{};
        base::check(datamunge_algebra_multivariate_polynomial_add(&a, &b, &c));
        return adopt(c);
    }

    [[nodiscard]] MultivariatePolynomial subtract(const MultivariatePolynomial& other) const {
        const auto a = view(), b = other.view();
        datamunge_algebra_MultivariatePolynomial c{};
        base::check(datamunge_algebra_multivariate_polynomial_subtract(&a, &b, &c));
        return adopt(c);
    }

    [[nodiscard]] MultivariatePolynomial multiply(const MultivariatePolynomial& other) const {
        const auto a = view(), b = other.view();
        datamunge_algebra_MultivariatePolynomial c{};
        base::check(datamunge_algebra_multivariate_polynomial_multiply(&a, &b, &c));
        return adopt(c);
    }

    [[nodiscard]] MultivariatePolynomial scale(double factor) const {
        const auto a = view();
        datamunge_algebra_MultivariatePolynomial c{};
        base::check(datamunge_algebra_multivariate_polynomial_scale(&a, factor, &c));
        return adopt(c);
    }

    /// @throws std::invalid_argument if this is the zero polynomial.
    [[nodiscard]] std::vector<int> leading_exponent(MonomialOrder order) const { return row(leading_index(order)); }

    [[nodiscard]] double leading_coefficient(MonomialOrder order) const { return coefficients_[leading_index(order)]; }

    [[nodiscard]] std::string to_string() const {
        const auto c = view();
        char* text = nullptr;
        base::check(datamunge_algebra_multivariate_polynomial_to_string(&c, &text));
        base::CBuffer<char> hold(text);
        return std::string(text);
    }

 private:
    /// @brief Read-only C view of this polynomial's storage.
    [[nodiscard]] datamunge_algebra_MultivariatePolynomial view() const {
        return {num_variables_, coefficients_.size(), const_cast<int*>(exponents_.data()),
                const_cast<double*>(coefficients_.data())};
    }

    /// @brief Exponent row of term @p t.
    [[nodiscard]] std::vector<int> row(std::size_t t) const {
        const auto width = static_cast<std::size_t>(num_variables_);
        return std::vector<int>(exponents_.begin() + static_cast<std::ptrdiff_t>(t * width),
                                exponents_.begin() + static_cast<std::ptrdiff_t>((t + 1) * width));
    }

    [[nodiscard]] std::size_t leading_index(MonomialOrder order) const {
        const auto c = view();
        std::size_t index = 0;
        base::check(datamunge_algebra_multivariate_polynomial_leading_term(
            &c, static_cast<datamunge_algebra_MonomialOrder>(order), &index));
        return index;
    }

    /// @brief Takes over (and releases) a C result.
    [[nodiscard]] static MultivariatePolynomial adopt(datamunge_algebra_MultivariatePolynomial& c) {
        struct Guard {
            datamunge_algebra_MultivariatePolynomial* p;
            ~Guard() { datamunge_algebra_MultivariatePolynomial_free(p); }
        } guard{&c};
        MultivariatePolynomial result;
        result.num_variables_ = c.num_variables;
        if (c.num_terms) {
            result.exponents_.assign(c.exponents, c.exponents + c.num_terms * static_cast<std::size_t>(c.num_variables));
            result.coefficients_.assign(c.coefficients, c.coefficients + c.num_terms);
        }
        return result;
    }

    /// @brief Builds this polynomial's terms through the C constructor (validating num_variables).
    void adopt_checked(int num_variables, const int* exponents, const double* coefficients, std::size_t count) {
        datamunge_algebra_MultivariatePolynomial c{};
        base::check(datamunge_algebra_multivariate_polynomial_from_terms(num_variables, exponents, coefficients,
                                                                          count, &c));
        *this = adopt(c);
    }

    int num_variables_;
    std::vector<int> exponents_;       ///< Flattened exponent rows, lexicographically increasing.
    std::vector<double> coefficients_; ///< Nonzero coefficient per term.
};

} // namespace datamunge::algebra
