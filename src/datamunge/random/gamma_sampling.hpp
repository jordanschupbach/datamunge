#pragma once
/// @file gamma_sampling.hpp
/// @brief Internal Marsaglia–Tsang gamma draws on the log scale (C++ names for kernels.h).

#include <datamunge/base/bridge.hpp>
#include <datamunge/random/distributions.hpp>
#include <datamunge/random/random.hpp>
#include "kernels.h"

namespace datamunge::random::detail {

/// @brief A uniform01 draw that is never zero.
inline long double positive_uniform(RandomGenerator& rng) {
  long double value = 0;
  datamunge_status status;
  {
    RandomSource source(rng);
    status = datamunge_random_positive_uniform(source.get(), &value);
  }
  base::check(status);
  return value;
}

/// @brief log_scale * log(Gamma(shape) draw), boosted below shape 1.
inline long double gamma_draw_log(RandomGenerator& rng, long double shape, long double log_scale) {
  long double value = 0;
  datamunge_status status;
  {
    RandomSource source(rng);
    status = datamunge_random_gamma_draw_log(source.get(), shape, log_scale, &value);
  }
  base::check(status);
  return value;
}

} // namespace datamunge::random::detail
