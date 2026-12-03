/// @file rmsprop.cpp
/// @brief RMSProp: C++ wrapper over the C API in rmsprop.h.
#include <datamunge/optim/rmsprop.hpp>

#include <datamunge/optim/rmsprop.h>
#include <datamunge/optim/detail/function_bridge.hpp>

namespace datamunge::optim {

RMSProp::RMSProp(RMSPropOptions options) : options_(options) {}

double RMSProp::optimize(DifferentiableFunction& function, std::vector<double>& coordinates) const {
  const datamunge_optim_RMSPropOptions options{options_.step_size, options_.decay_rate, options_.epsilon, options_.max_iterations, options_.tolerance};
  detail::FunctionBridge bridge(&coordinates);
  const auto table = bridge.differentiable(function);
  double value = 0.0;
  base::check(datamunge_optim_RMSProp_optimize(&options, &table, coordinates.data(), coordinates.size(), &value));
  return value;
}

} // namespace datamunge::optim
