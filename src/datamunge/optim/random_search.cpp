/// @file
/// @brief RandomSearch and SolisWets as wrappers over the C implementation (random_search.h).

#include <datamunge/optim/random_search.h>

#include <datamunge/base/bridge.hpp>
#include <datamunge/optim/detail/function_bridge.hpp>
#include <datamunge/optim/random_search.hpp>

namespace datamunge::optim {

RandomSearch::RandomSearch(RandomSearchOptions options) : options_(options) {}

double RandomSearch::optimize(ArbitraryFunction& function, std::vector<double>& coordinates,
                              const std::vector<double>& lower,
                              const std::vector<double>& upper) const {
  const datamunge_optim_RandomSearchOptions o{options_.evaluations, options_.seed,
                                              static_cast<datamunge_optim_RandomDesign>(options_.design)};
  detail::FunctionBridge bridge;
  const auto             table = bridge.arbitrary(function);
  double                 value = 0.0;
  base::check(datamunge_optim_RandomSearch_optimize(&o, &table, coordinates.data(), coordinates.size(), lower.data(),
                                                    lower.size(), upper.data(), upper.size(), &value));
  return value;
}

SolisWets::SolisWets(SolisWetsOptions options) : options_(options) {}

double SolisWets::optimize(ArbitraryFunction& function, std::vector<double>& coordinates,
                           const std::vector<double>& lower,
                           const std::vector<double>& upper) const {
  const datamunge_optim_SolisWetsOptions o{options_.evaluations, options_.seed, options_.initial_step};
  detail::FunctionBridge bridge;
  const auto             table = bridge.arbitrary(function);
  double                 value = 0.0;
  base::check(datamunge_optim_SolisWets_optimize(&o, &table, coordinates.data(), coordinates.size(), lower.data(),
                                                 lower.size(), upper.data(), upper.size(), &value));
  return value;
}

} // namespace datamunge::optim
