/// @file variates.cpp
/// @brief Gamma, chi-square and binomial variates as wrappers over random/variates.h.
#include <datamunge/random/variates.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/random/variates.h>

namespace datamunge::random {
namespace {

/// @brief Runs a C sampler on @p rng's source, then rethrows its error after syncing the spare.
template <typename T, typename F>
T draw(RandomGenerator& rng, F&& call) {
  T value{};
  datamunge_status status;
  {
    RandomSource source(rng);
    status = call(source.get(), &value);
  }
  base::check(status);
  return value;
}

} // namespace

double gamma_variate(RandomGenerator& rng, double shape, double scale) {
  return draw<double>(rng, [&](datamunge_random_Source* s, double* out) {
    return datamunge_random_gamma_variate(s, shape, scale, out);
  });
}

double chi_squared_variate(RandomGenerator& rng, double df) {
  return draw<double>(rng, [&](datamunge_random_Source* s, double* out) {
    return datamunge_random_chi_squared_variate(s, df, out);
  });
}

std::size_t binomial_variate(RandomGenerator& rng, std::size_t trials, double probability) {
  return draw<std::size_t>(rng, [&](datamunge_random_Source* s, std::size_t* out) {
    return datamunge_random_binomial_variate(s, trials, probability, out);
  });
}

} // namespace datamunge::random
