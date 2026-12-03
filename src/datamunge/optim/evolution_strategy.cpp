/// @file evolution_strategy.cpp
/// @brief EvolutionStrategy wrapper over the C implementation (evolution_strategy.h).
#include <datamunge/optim/evolution_strategy.h>

#include <datamunge/optim/detail/function_bridge.hpp>
#include <datamunge/optim/evolution_strategy.hpp>

namespace datamunge::optim {

EvolutionStrategy::EvolutionStrategy(EvolutionStrategyOptions options) : options_(options) {}

double EvolutionStrategy::optimize(
    ArbitraryFunction&         function,
    std::vector<double>&       coordinates,
    const std::vector<double>& lower_bound,
    const std::vector<double>& upper_bound) const {
  const datamunge_optim_EvolutionStrategyOptions options{
      options_.mu,
      options_.offspring_size,
      base::text(options_.strategy),
      options_.initial_step_size,
      options_.max_generations,
      options_.tolerance,
      options_.seed};
  detail::FunctionBridge bridge;
  const auto             table = bridge.arbitrary(function);
  double                 value = 0.0;
  base::check(datamunge_optim_EvolutionStrategy_optimize(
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
