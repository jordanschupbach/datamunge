#pragma once
/// @file noncentral_t_kernels.hpp
/// @brief Internal noncentral-t normal tails and radial integral (C++ names for kernels.h).

#include "beta_kernels.hpp"

namespace datamunge::random::detail {

/// @brief log Phi(z), with an asymptotic expansion in the far lower tail.
inline long double noncentral_t_log_normal(long double z) { return datamunge_random_noncentral_t_log_normal(z); }

/// @brief log(Phi(hi) - Phi(lo)) for hi - lo = width = exp(log_width).
inline long double normal_interval_log(long double lo, long double hi, long double width, long double log_width) {
  return datamunge_random_normal_interval_log(lo, hi, width, log_width);
}

/// @brief exp(x) - 1 - x, by series near zero.
inline long double exponential_deviance(long double x) { return datamunge_random_exponential_deviance(x); }

/// @brief Noncentral t tail at a positive cutoff, by adaptive integration over the log radius.
inline long double noncentral_t_integrated_tail(long double x, long double df, long double delta, bool lower) {
  return datamunge_random_noncentral_t_integrated_tail(x, df, delta, lower ? 1 : 0);
}

} // namespace datamunge::random::detail
