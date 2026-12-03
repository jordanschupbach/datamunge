/// @file
/// @brief AdaptiveDifferentialEvolution as a wrapper over the C implementation
///        (adaptive_differential_evolution.h).

#include <datamunge/optim/adaptive_differential_evolution.h>

#include <datamunge/base/bridge.hpp>
#include <datamunge/optim/adaptive_differential_evolution.hpp>
#include <datamunge/optim/detail/function_bridge.hpp>

namespace datamunge::optim {

AdaptiveDifferentialEvolution::AdaptiveDifferentialEvolution(AdaptiveDEOptions options) : options_(options) {}

double AdaptiveDifferentialEvolution::optimize(ArbitraryFunction& function, std::vector<double>& coordinates,
                                                const std::vector<double>& lower,
                                                const std::vector<double>& upper) const {
  datamunge_optim_AdaptiveDEOptions o{};
  o.evaluations        = options_.evaluations;
  o.seed               = options_.seed;
  o.method             = static_cast<datamunge_optim_AdaptiveDEMethod>(options_.method);
  o.population         = options_.population;
  o.pbest_fraction     = options_.pbest_fraction;
  o.jade_learning      = options_.jade_learning;
  o.learning_period    = options_.learning_period;
  o.history_size       = options_.history_size;
  o.minimum_population = options_.minimum_population;
  o.archive            = options_.archive ? 1 : 0;
  detail::FunctionBridge bridge;
  const auto             table = bridge.arbitrary(function);
  double                 value = 0.0;
  base::check(datamunge_optim_AdaptiveDifferentialEvolution_optimize(&o, &table, coordinates.data(),
                                                                     coordinates.size(), lower.data(), lower.size(),
                                                                     upper.data(), upper.size(), &value));
  return value;
}

} // namespace datamunge::optim
