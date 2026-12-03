/// @file harmony_search.cpp
/// @brief HarmonySearch: C++ wrapper over the C API in harmony_search.h.
#include <datamunge/optim/harmony_search.hpp>

#include <datamunge/optim/harmony_search.h>
#include <datamunge/optim/detail/function_bridge.hpp>

namespace datamunge::optim {

HarmonySearch::HarmonySearch(HarmonySearchOptions options) : options_(options) {}

double HarmonySearch::optimize(ArbitraryFunction& function, std::vector<double>& coordinates,
                       const std::vector<double>& lower_bound, const std::vector<double>& upper_bound) const {
  const datamunge_optim_HarmonySearchOptions options{options_.population_size,           options_.memory_consideration_rate,
                                                    options_.pitch_adjustment_rate,     options_.bandwidth_fraction,
                                                    options_.max_iterations,            options_.tolerance,
                                                    options_.seed};
  detail::FunctionBridge bridge(&coordinates);
  const auto table = bridge.arbitrary(function);
  double value = 0.0;
  base::check(datamunge_optim_HarmonySearch_optimize(&options, &table, coordinates.data(), coordinates.size(),
                                             lower_bound.data(), lower_bound.size(), upper_bound.data(),
                                             upper_bound.size(), &value));
  return value;
}

} // namespace datamunge::optim
