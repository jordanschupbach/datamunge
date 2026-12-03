#pragma once

/// @file empirical_covariance.hpp
/// @brief Shared wide-precision empirical covariance with common data scaling (wraps the private C API in
///        empirical_covariance.h).

#include <datamunge/base/bridge.hpp>
#include <datamunge/linalg/dense_matrix.hpp>

#include "empirical_covariance.h"

#include <vector>

namespace datamunge::stats::detail {

/// @brief Wide-precision observations and covariance matrices.
using CovarianceMatrix = linalg::DenseMatrix<long double>;

/// @brief Centered observations and maximum-likelihood covariance on a common working scale.
struct EmpiricalCovariance {
    CovarianceMatrix data;       ///< Working observations after optional centering and common scaling.
    CovarianceMatrix covariance; ///< Working covariance, divided by the number of original observations.
    std::vector<double> location; ///< Column means in original units, or zero when supplied.
    long double scale;            ///< Common factor for restoring original data units.
};

/// @brief Computes empirical covariance using working precision and a common scale.
inline EmpiricalCovariance empirical_covariance(const linalg::DenseMatrix<double>& observations, bool assume_centered) {
    datamunge_stats_EmpiricalCovariance c{};
    base::check(datamunge_stats_empirical_covariance(
        datamunge_cmat_f64_of(observations.data().data(), observations.rows(), observations.cols()),
        assume_centered ? 1 : 0, &c));
    struct Release {
        datamunge_stats_EmpiricalCovariance* p;
        ~Release() { datamunge_stats_EmpiricalCovariance_clear(p); }
    } release{&c};
    const std::size_t n = c.rows, p = c.cols;
    return EmpiricalCovariance{CovarianceMatrix(n, p, std::vector<long double>(c.data, c.data + n * p)),
                               CovarianceMatrix(p, p, std::vector<long double>(c.covariance, c.covariance + p * p)),
                               std::vector<double>(c.location, c.location + p), c.scale};
}

} // namespace datamunge::stats::detail
