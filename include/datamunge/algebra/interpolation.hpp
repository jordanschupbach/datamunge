#pragma once

#include <datamunge/algebra/interpolation.h>
#include <datamunge/algebra/polynomial.hpp>
#include <datamunge/base/bridge.hpp>

#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

namespace datamunge::algebra {

/// @brief The unique polynomial of degree < n through the n points (xs[i], ys[i]), built via
///        Lagrange's basis-polynomial formula (O(n^2)).
/// @throws std::invalid_argument if xs/ys sizes disagree, are empty, or xs has a duplicate.
[[nodiscard]] inline Polynomial lagrange_interpolate(const std::vector<double>& xs, const std::vector<double>& ys) {
    std::vector<double> out(xs.size());
    std::size_t n = 0;
    base::check(datamunge_algebra_lagrange_interpolate(xs.data(), xs.size(), ys.data(), ys.size(), out.data(), &n));
    out.resize(n);
    return Polynomial(std::move(out));
}

/// @brief The same unique interpolating polynomial as lagrange_interpolate(), built instead via
///        Newton's divided differences (an O(n^2) triangular table, then expanded into
///        standard-basis coefficients). Included as the classical alternative construction:
///        useful when points are added incrementally, since the divided-difference table
///        extends by one row per new point rather than being rebuilt from scratch.
/// @throws std::invalid_argument if xs/ys sizes disagree, are empty, or xs has a duplicate.
[[nodiscard]] inline Polynomial newton_interpolate(const std::vector<double>& xs, const std::vector<double>& ys) {
    std::vector<double> out(xs.size());
    std::size_t n = 0;
    base::check(datamunge_algebra_newton_interpolate(xs.data(), xs.size(), ys.data(), ys.size(), out.data(), &n));
    out.resize(n);
    return Polynomial(std::move(out));
}

} // namespace datamunge::algebra
