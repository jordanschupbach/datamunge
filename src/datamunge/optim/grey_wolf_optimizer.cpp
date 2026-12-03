/// @file grey_wolf_optimizer.cpp
/// @brief GreyWolfOptimizer: C++ wrapper over the C API in grey_wolf_optimizer.h.
#include <datamunge/optim/grey_wolf_optimizer.hpp>

#include <datamunge/optim/grey_wolf_optimizer.h>
#include <datamunge/optim/detail/function_bridge.hpp>

namespace datamunge::optim {

GreyWolfOptimizer::GreyWolfOptimizer(GreyWolfOptimizerOptions options) : options_(options) {}

double GreyWolfOptimizer::optimize(ArbitraryFunction& function, std::vector<double>& coordinates,
                       const std::vector<double>& lower_bound, const std::vector<double>& upper_bound) const {
  const datamunge_optim_GreyWolfOptimizerOptions options{options_.population_size, options_.max_iterations,
                                                        options_.tolerance, options_.seed};
  detail::FunctionBridge bridge(&coordinates);
  const auto table = bridge.arbitrary(function);
  double value = 0.0;
  base::check(datamunge_optim_GreyWolfOptimizer_optimize(&options, &table, coordinates.data(), coordinates.size(),
                                             lower_bound.data(), lower_bound.size(), upper_bound.data(),
                                             upper_bound.size(), &value));
  return value;
}

} // namespace datamunge::optim
