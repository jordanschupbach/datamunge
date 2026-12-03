/// @file simplex_sampling.cpp
/// @brief Dirichlet and Dirichlet–multinomial samplers as wrappers over random/variates.h.
#include <datamunge/random/simplex.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/random/variates.h>

namespace datamunge::random {

std::vector<double> dirichlet_sample(RandomGenerator& rng, const std::vector<double>& concentration) {
  std::vector<double> result(concentration.size());
  datamunge_status status;
  {
    RandomSource source(rng);
    status = datamunge_random_dirichlet_sample(source.get(), concentration.data(), concentration.size(),
                                               result.data());
  }
  base::check(status);
  return result;
}

std::vector<std::size_t> dirichlet_multinomial_sample(RandomGenerator& rng, std::size_t trials,
                                                       const std::vector<double>& concentration) {
  std::vector<std::size_t> result(concentration.size());
  datamunge_status status;
  {
    RandomSource source(rng);
    status = datamunge_random_dirichlet_multinomial_sample(source.get(), trials, concentration.data(),
                                                           concentration.size(), result.data());
  }
  base::check(status);
  return result;
}

} // namespace datamunge::random
