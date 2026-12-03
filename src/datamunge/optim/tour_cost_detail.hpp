#pragma once

/// @file
/// @brief Shape and numeric validation shared by symmetric tour optimizers.

#include "tour_cost_detail.h"

#include <datamunge/base/bridge.hpp>

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <vector>

namespace datamunge::optim::detail {

/// @brief Validate complete symmetric tour costs and obtain a normalization scale.
/// @param distances Square matrix with at least three rows, diagonal zero and positive edge costs.
/// @return Smallest positive edge cost.
/// @throws std::invalid_argument Malformed graph or costs outside the finite tour range.
inline long double validate_tour_costs(const std::vector<std::vector<double>>& distances) {
  std::vector<const double*> rows;
  std::vector<std::size_t> sizes;
  rows.reserve(distances.size());
  sizes.reserve(distances.size());
  for (const auto& row : distances) {
    rows.push_back(row.data());
    sizes.push_back(row.size());
  }
  long double minimum = 0;
  base::check(datamunge_optim_detail_validate_tour_costs(rows.data(), sizes.data(), rows.size(), &minimum));
  return minimum;
}

/// @brief Sum the length of a valid permutation including its closing edge.
/// @param distances Valid symmetric cost matrix.
/// @param tour Nonempty permutation of the city identifiers.
/// @return Complete tour length.
inline long double tour_cost(const std::vector<std::vector<double>>& distances,
                             const std::vector<std::size_t>& tour) {
  std::vector<const double*> rows;
  rows.reserve(distances.size());
  for (const auto& row : distances) rows.push_back(row.data());
  return datamunge_optim_detail_tour_cost(rows.data(), tour.data(), tour.size());
}

} // namespace datamunge::optim::detail
