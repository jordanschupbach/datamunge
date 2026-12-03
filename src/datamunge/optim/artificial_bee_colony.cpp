/// @file artificial_bee_colony.cpp
/// @brief ArtificialBeeColony wrapper over the C implementation (artificial_bee_colony.h).
#include <datamunge/optim/artificial_bee_colony.h>

#include <datamunge/optim/artificial_bee_colony.hpp>
#include <datamunge/optim/detail/function_bridge.hpp>

namespace datamunge::optim {

ArtificialBeeColony::ArtificialBeeColony(ArtificialBeeColonyOptions options) : options_(options) {}

double ArtificialBeeColony::optimize(
    ArbitraryFunction&         function,
    std::vector<double>&       coordinates,
    const std::vector<double>& lower_bound,
    const std::vector<double>& upper_bound) const {
  const datamunge_optim_ArtificialBeeColonyOptions options{
      options_.population_size,
      options_.abandonment_limit,
      options_.max_generations,
      options_.tolerance,
      options_.seed};
  detail::FunctionBridge bridge;
  const auto             table = bridge.arbitrary(function);
  double                 value = 0.0;
  base::check(datamunge_optim_ArtificialBeeColony_optimize(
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
