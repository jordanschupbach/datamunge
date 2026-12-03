/// @file
/// @brief EvolutionaryProgramming as a wrapper over the C implementation
///        (evolutionary_programming.h).

#include <datamunge/optim/evolutionary_programming.h>

#include <datamunge/base/bridge.hpp>
#include <datamunge/optim/detail/function_bridge.hpp>
#include <datamunge/optim/evolutionary_programming.hpp>

namespace datamunge::optim {

EvolutionaryProgramming::EvolutionaryProgramming(EvolutionaryProgrammingOptions options) : options_(options) {}

double EvolutionaryProgramming::optimize(ArbitraryFunction& function, std::vector<double>& coordinates,
                                          const std::vector<double>& lower,
                                          const std::vector<double>& upper) const {
  const datamunge_optim_EvolutionaryProgrammingOptions o{options_.evaluations, options_.seed, options_.population,
                                                         options_.opponents, options_.initial_scale};
  detail::FunctionBridge bridge;
  const auto             table = bridge.arbitrary(function);
  double                 value = 0.0;
  base::check(datamunge_optim_EvolutionaryProgramming_optimize(&o, &table, coordinates.data(), coordinates.size(),
                                                               lower.data(), lower.size(), upper.data(),
                                                               upper.size(), &value));
  return value;
}

} // namespace datamunge::optim
