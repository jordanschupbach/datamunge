/// @file
/// @brief NaturalEvolutionSearch as a wrapper over the C implementation
///        (natural_evolution_search.h).

#include <datamunge/optim/natural_evolution_search.h>

#include <datamunge/base/bridge.hpp>
#include <datamunge/optim/detail/function_bridge.hpp>
#include <datamunge/optim/natural_evolution_search.hpp>

namespace datamunge::optim {

NaturalEvolutionSearch::NaturalEvolutionSearch(NaturalSearchOptions options) : options_(options) {}

double NaturalEvolutionSearch::optimize(ArbitraryFunction& function, std::vector<double>& coordinates,
                                         const std::vector<double>& lower,
                                         const std::vector<double>& upper) const {
  datamunge_optim_NaturalSearchOptions o{};
  o.evaluations         = options_.evaluations;
  o.seed                = options_.seed;
  o.method              = static_cast<datamunge_optim_NaturalSearchMethod>(options_.method);
  o.population          = options_.population;
  o.scale               = options_.scale;
  o.learning_rate       = options_.learning_rate;
  o.covariance_rate     = options_.covariance_rate;
  o.retained_directions = options_.retained_directions;
  detail::FunctionBridge bridge;
  const auto             table = bridge.arbitrary(function);
  double                 value = 0.0;
  base::check(datamunge_optim_NaturalEvolutionSearch_optimize(&o, &table, coordinates.data(), coordinates.size(),
                                                              lower.data(), lower.size(), upper.data(), upper.size(),
                                                              &value));
  return value;
}

} // namespace datamunge::optim
