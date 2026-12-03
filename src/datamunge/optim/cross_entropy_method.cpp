/// @file cross_entropy_method.cpp
/// @brief CrossEntropyMethod wrapper over the C implementation (cross_entropy_method.h).
#include <datamunge/optim/cross_entropy_method.h>

#include <datamunge/optim/cross_entropy_method.hpp>
#include <datamunge/optim/detail/function_bridge.hpp>

namespace datamunge::optim {

CrossEntropyMethod::CrossEntropyMethod(CrossEntropyMethodOptions options) : options_(options) {}

double CrossEntropyMethod::optimize(
    ArbitraryFunction&         function,
    std::vector<double>&       coordinates,
    const std::vector<double>& lower_bound,
    const std::vector<double>& upper_bound) const {
  const datamunge_optim_CrossEntropyMethodOptions options{
      options_.population_size,
      options_.elite_ratio,
      options_.initial_std_dev,
      options_.smoothing,
      options_.max_iterations,
      options_.tolerance,
      options_.seed};
  detail::FunctionBridge bridge;
  const auto             table = bridge.arbitrary(function);
  double                 value = 0.0;
  base::check(datamunge_optim_CrossEntropyMethod_optimize(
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
