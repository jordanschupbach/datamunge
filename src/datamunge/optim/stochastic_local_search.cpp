/// @file stochastic_local_search.cpp
/// @brief C++ wrappers over the C stochastic local and hybrid searches (optim/stochastic_local_search.h).

#include <datamunge/optim/stochastic_local_search.h>

#include <datamunge/base/bridge.hpp>
#include <datamunge/optim/detail/function_bridge.hpp>
#include <datamunge/optim/stochastic_local_search.hpp>

namespace datamunge::optim {

StochasticLocalSearch::StochasticLocalSearch(StochasticLocalOptions options) : options_(options) {}

double StochasticLocalSearch::optimize(ArbitraryFunction& function, std::vector<double>& coordinates,
                                       const std::vector<double>& lower,
                                       const std::vector<double>& upper) const {
  const datamunge_optim_StochasticLocalOptions o{options_.evaluations, options_.seed,
                                                 static_cast<datamunge_optim_StochasticLocalMethod>(options_.method),
                                                 options_.initial_scale, options_.update_interval,
                                                 options_.scale_factor};
  detail::FunctionBridge bridge;
  const auto table = bridge.arbitrary(function);
  double value = 0.0;
  base::check(datamunge_optim_StochasticLocalSearch_optimize(&o, &table, coordinates.data(), coordinates.size(),
                                                             lower.data(), lower.size(), upper.data(), upper.size(),
                                                             &value));
  return value;
}

HybridRandomSearch::HybridRandomSearch(HybridSearchOptions options) : options_(options) {}

double HybridRandomSearch::optimize(ArbitraryFunction& function, std::vector<double>& coordinates,
                                     const std::vector<double>& lower,
                                     const std::vector<double>& upper) const {
  const datamunge_optim_HybridSearchOptions o{options_.evaluations,
                                              options_.seed,
                                              static_cast<datamunge_optim_HybridSearchMethod>(options_.method),
                                              options_.local_evaluations,
                                              options_.local_step,
                                              options_.hop_scale,
                                              options_.temperature,
                                              options_.sample_batch,
                                              options_.sample_fraction,
                                              options_.linkage_scale};
  detail::FunctionBridge bridge;
  const auto table = bridge.arbitrary(function);
  double value = 0.0;
  base::check(datamunge_optim_HybridRandomSearch_optimize(&o, &table, coordinates.data(), coordinates.size(),
                                                          lower.data(), lower.size(), upper.data(), upper.size(),
                                                          &value));
  return value;
}

} // namespace datamunge::optim
