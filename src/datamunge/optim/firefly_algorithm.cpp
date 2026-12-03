/// @file firefly_algorithm.cpp
/// @brief FireflyAlgorithm wrapper over the C implementation (firefly_algorithm.h).
#include <datamunge/optim/firefly_algorithm.h>

#include <datamunge/optim/detail/function_bridge.hpp>
#include <datamunge/optim/firefly_algorithm.hpp>

namespace datamunge::optim {

FireflyAlgorithm::FireflyAlgorithm(FireflyAlgorithmOptions options) : options_(options) {}

double FireflyAlgorithm::optimize(
    ArbitraryFunction&         function,
    std::vector<double>&       coordinates,
    const std::vector<double>& lower_bound,
    const std::vector<double>& upper_bound) const {
  const datamunge_optim_FireflyAlgorithmOptions options{
      options_.population_size,
      options_.attractiveness_at_zero,
      options_.light_absorption,
      options_.randomization_step,
      options_.randomization_decay,
      options_.max_iterations,
      options_.tolerance,
      options_.seed};
  detail::FunctionBridge bridge;
  const auto             table = bridge.arbitrary(function);
  double                 value = 0.0;
  base::check(datamunge_optim_FireflyAlgorithm_optimize(
      &options,
      &table,
      coordinates.data(),
      coordinates.size(),
      lower_bound.data(),
      lower_bound.size(),
      upper_bound.data(),
      upper_bound.size(),
      &value));
  return value;
}

} // namespace datamunge::optim
