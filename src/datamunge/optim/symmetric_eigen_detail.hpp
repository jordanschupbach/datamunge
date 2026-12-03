#pragma once

/// @file
/// @brief Shared symmetric eigensolver used by covariance and exponential updates.

#include "symmetric_eigen_detail.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace datamunge::optim::detail {

/// @brief Owned eigenpairs of a real symmetric matrix.
struct EigenSystem {
    std::vector<double> values; ///< Eigenvalues floored at the requested lower limit.
    std::vector<double> vectors; ///< Row-major matrix whose columns are eigenvectors.
};

/// @brief Apply largest-off-diagonal Jacobi rotations to a symmetric covariance copy.
/// @param matrix Owned row-major n by n symmetric matrix.
/// @param n Matrix dimension.
/// @param floor Smallest permitted returned eigenvalue.
/// @return Unsorted eigenvectors and associated eigenvalues.
/// Uses at most 20*n*n+1 rotations and absolute 1e-14 off-diagonal stopping.
inline EigenSystem symmetric_eigensystem(std::vector<double> matrix, const std::size_t n, double floor) {
    EigenSystem result{std::vector<double>(n), std::vector<double>(n * n, 0.0)};
    datamunge_optim_detail_symmetric_eigensystem(matrix.data(), n, floor, result.values.data(), result.vectors.data());
    return result;
}

} // namespace datamunge::optim::detail
