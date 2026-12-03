#pragma once
/// @file count_likelihood.hpp
/// @brief Internal negative binomial and Poisson log masses (C++ names for kernels.h).

#include "beta_kernels.hpp"
#include <cstddef>

namespace datamunge::random::detail {

/// @brief Log mass of a negative binomial with the given mean, shape and odds.
inline long double negative_binomial_log_mass(std::size_t k, long double mean, long double a, long double odds) {
  return datamunge_random_negative_binomial_log_mass(k, mean, a, odds);
}

/// @brief Log Poisson mass with log mean @p eta.
inline long double poisson_log_mass(long double count, long double eta, long double mean) {
  return datamunge_random_poisson_log_mass(count, eta, mean);
}

} // namespace datamunge::random::detail
