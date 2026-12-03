#pragma once

/// @file functional_grid.hpp
/// @brief Shared quadrature for functional models on a common grid.

#include "functional_grid.h"

#include <datamunge/base/bridge.hpp>

#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

/// @brief Internal numerical helpers shared by functional models.
namespace datamunge::fda::detail {

/// @brief Computes positive trapezoidal weights on a finite strictly increasing grid.
/// @param grid At least two finite grid points in strictly increasing order.
/// @return One positive integration weight per grid point.
/// @throws std::invalid_argument If the grid is malformed.
/// @throws std::overflow_error If a positive weight cannot be represented.
inline std::vector<double> trapezoidal_weights(const std::vector<double>& grid) {
    std::vector<double> output(grid.size());
    base::check(datamunge_fda_detail_trapezoidal_weights(grid.data(), grid.size(), output.data()));
    return output;
}

} // namespace datamunge::fda::detail
