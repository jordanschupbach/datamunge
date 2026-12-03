#pragma once
/// @file simplex_detail.hpp
/// @brief Parameter checks for simplex probabilities and sampling.

#include <datamunge/base/bridge.hpp>
#include <datamunge/random/variates.h>
#include <stdexcept>
#include <vector>

/// @brief Validation shared by the simplex probability and sampling routines.
namespace datamunge::random::simplex_detail {

/// @brief Checks that the concentration vector is nonempty and positive and finite.
/// @param concentration Proposed shape for every category.
/// @throws std::invalid_argument Empty vector or invalid concentration.
inline void check_concentration(const std::vector<double>& concentration) {
  base::check(datamunge_random_check_concentration(concentration.data(), concentration.size()));
}

} // namespace datamunge::random::simplex_detail
