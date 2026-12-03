#pragma once

#include <datamunge/algebra/calculus.h>
#include <datamunge/algebra/expression.hpp>
#include <datamunge/algebra/polynomial.hpp>
#include <datamunge/base/bridge.hpp>

#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace datamunge::algebra {

namespace detail {

[[nodiscard]] inline double simpson_estimate(const Expr& f, const std::string& var, double a, double b) {
    double out = 0.0;
    const datamunge_algebra_ExprNode* unbound = nullptr;
    const datamunge_status status =
        datamunge_algebra_simpson_estimate(expr_c_node(f), base::text(var), a, b, &out, &unbound);
    if (unbound) {
        const datamunge_text name = datamunge_algebra_ExprNode_name(unbound);
        throw std::invalid_argument("no binding provided for variable '" + std::string(name.data, name.size) + "'");
    }
    base::check(status);
    return out;
}

// Classical adaptive Simpson's rule (McKeeman 1962): compares the whole-interval estimate
// against the sum of its two half-interval estimates; their difference gives a cheap
// Richardson-extrapolation error estimate (the true error is close to 1/15th of that
// difference), so the interval is only subdivided further where the two disagree by more than
// `tol`, concentrating work on the parts of [a, b] where f actually varies quickly.
[[nodiscard]] inline double adaptive_simpson_recurse(const Expr& f, const std::string& var, double a, double b,
                                                      double whole, double tol, int depth) {
    double out = 0.0;
    const datamunge_algebra_ExprNode* unbound = nullptr;
    const datamunge_status status = datamunge_algebra_adaptive_simpson_recurse(
        expr_c_node(f), base::text(var), a, b, whole, tol, depth, &out, &unbound);
    if (unbound) {
        const datamunge_text name = datamunge_algebra_ExprNode_name(unbound);
        throw std::invalid_argument("no binding provided for variable '" + std::string(name.data, name.size) + "'");
    }
    base::check(status);
    return out;
}

} // namespace detail

/// @brief The definite integral of f (with every other name in f bound as usual by evaluate())
///        from a to b with respect to var, via adaptive Simpson's rule -- a numeric fallback/
///        complement to Expr::integrate() for cases outside that method's supported symbolic
///        forms (e.g. sin(x)*cos(x), or any other integrand it throws on), or simply to check
///        a symbolic result. Handles a > b by returning the negated integral over [b, a].
/// @param tolerance Target absolute error per the adaptive refinement's own error estimate; not
///        a hard guarantee for a pathological (e.g. discontinuous or highly oscillatory)
///        integrand.
/// @param max_depth Hard cap on recursive bisection depth, bounding worst-case cost.
[[nodiscard]] inline double definite_integral(const Expr& f, const std::string& var, double a, double b,
                                               double tolerance = 1e-9, int max_depth = 50) {
    double out = 0.0;
    const datamunge_algebra_ExprNode* unbound = nullptr;
    const datamunge_status status = datamunge_algebra_definite_integral(
        expr_c_node(f), base::text(var), a, b, tolerance, max_depth, &out, &unbound);
    if (unbound) {
        const datamunge_text name = datamunge_algebra_ExprNode_name(unbound);
        throw std::invalid_argument("no binding provided for variable '" + std::string(name.data, name.size) + "'");
    }
    base::check(status);
    return out;
}

/// @brief The degree-`order` Taylor polynomial of f around var = center, built from `order`
///        repeated symbolic differentiations of f (each evaluated at center and divided by the
///        matching factorial) -- the returned polynomial q approximates f near center as
///        q.evaluate(x - center), NOT q.evaluate(x) directly (q's coefficients are for powers
///        of (x - center), matching the standard Taylor series form
///        f(x) ~= sum_k f^(k)(center)/k! * (x-center)^k).
/// @throws std::invalid_argument if order is negative, or std::invalid_argument propagated from
///         Expr::differentiate() if f contains a non-constant exponent.
[[nodiscard]] inline Polynomial taylor_series(const Expr& f, const std::string& var, double center, int order) {
    std::vector<double> coeffs(order >= 0 ? static_cast<std::size_t>(order) + 1 : 0);
    const datamunge_algebra_ExprNode* unbound = nullptr;
    const datamunge_status status =
        datamunge_algebra_taylor_series(expr_c_node(f), base::text(var), center, order, coeffs.data(), &unbound);
    if (unbound) {
        const datamunge_text name = datamunge_algebra_ExprNode_name(unbound);
        throw std::invalid_argument("no binding provided for variable '" + std::string(name.data, name.size) + "'");
    }
    base::check(status);
    return Polynomial(std::move(coeffs));
}

} // namespace datamunge::algebra
