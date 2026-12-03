#pragma once
/// @file beta_kernels.hpp
/// @brief Internal stable beta normalizers, deviances and large-shape tails (C++ names for the
///        C kernels in kernels.h).

#include <datamunge/random/distributions.hpp>
#include "kernels.h"
#include <cmath>

namespace datamunge::random::detail {

/// @brief Stirling log-gamma remainder at a large positive argument (x >= 16).
inline long double stirling_remainder(long double x) { return datamunge_random_stirling_remainder(x); }

/// @brief log Gamma(x + delta) - log Gamma(x), stable for large x.
inline long double gamma_increment(long double x, long double delta) {
  return datamunge_random_gamma_increment(x, delta);
}

/// @brief log B(a, b) through gamma_increment.
inline long double count_log_beta(long double a, long double b) { return datamunge_random_count_log_beta(a, b); }

/// @brief Beta deviance at a cutoff with success odds @p odds and the given crossing.
inline long double beta_deviance(long double a, long double b, long double odds, long double crossing) {
  return datamunge_random_beta_deviance(a, b, odds, crossing);
}

/// @brief Log beta kernel of the saddle-point form.
inline long double beta_kernel_log(long double a, long double b, long double deviance) {
  return datamunge_random_beta_kernel_log(a, b, deviance);
}

/// @brief 2 (d - log1p d) / d^2 - 1, by series near zero.
inline long double relative_deviance_correction(long double d) {
  return datamunge_random_relative_deviance_correction(d);
}

/// @brief Normal-approximation beta tail for very large shapes.
inline long double large_beta_tail(long double a, long double b, long double crossing, long double deviance,
                                   bool lower_tail) {
  return datamunge_random_large_beta_tail(a, b, crossing, deviance, lower_tail ? 1 : 0);
}

} // namespace datamunge::random::detail
