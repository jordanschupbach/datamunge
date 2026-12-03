#pragma once

#include <datamunge/algebra/polynomial.hpp>
#include <datamunge/algebra/resultant.h>
#include <datamunge/base/bridge.hpp>

#include <cstddef>
#include <vector>

namespace datamunge::algebra {

namespace detail {

[[nodiscard]] inline std::vector<std::vector<double>> sylvester_matrix(const Polynomial& a, const Polynomial& b) {
    const auto& ca = a.coefficients();
    const auto& cb = b.coefficients();
    double* flat = nullptr;
    std::size_t size = 0;
    base::check(datamunge_algebra_sylvester_matrix(ca.data(), ca.size(), cb.data(), cb.size(), &flat, &size));
    base::CBuffer<double> owned(flat);
    std::vector<std::vector<double>> mat(size, std::vector<double>(size, 0.0));
    for (std::size_t i = 0; i < size; ++i)
        for (std::size_t j = 0; j < size; ++j) mat[i][j] = flat[i * size + j];
    return mat;
}

[[nodiscard]] inline double determinant(std::vector<std::vector<double>> mat) {
    const std::size_t n = mat.size();
    std::vector<double> flat(n * n, 0.0);
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t k = 0; k < n && k < mat[i].size(); ++k) flat[i * n + k] = mat[i][k];
    double det = 0.0;
    base::check(datamunge_algebra_determinant(flat.data(), n, &det));
    return det;
}

} // namespace detail

/// @brief The resultant of a and b: the determinant of their Sylvester matrix. Zero if and
///        only if a and b share a common root (equivalently, a nonconstant common factor).
[[nodiscard]] inline double resultant(const Polynomial& a, const Polynomial& b) {
    const auto& ca = a.coefficients();
    const auto& cb = b.coefficients();
    double out = 0.0;
    base::check(datamunge_algebra_resultant(ca.data(), ca.size(), cb.data(), cb.size(), &out));
    return out;
}

/// @brief The discriminant of p: `(-1)^(n(n-1)/2) * resultant(p, p') / lc(p)`, where n =
///        degree(p). Zero if and only if p has a repeated root.
[[nodiscard]] inline double discriminant(const Polynomial& p) {
    const auto& c = p.coefficients();
    double out = 0.0;
    base::check(datamunge_algebra_discriminant(c.data(), c.size(), &out));
    return out;
}

} // namespace datamunge::algebra
