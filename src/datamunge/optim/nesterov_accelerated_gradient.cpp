/// @file nesterov_accelerated_gradient.cpp
/// @brief NesterovAcceleratedGradient: C++ wrapper over the C API in nesterov_accelerated_gradient.h.
#include <datamunge/optim/nesterov_accelerated_gradient.hpp>

#include <datamunge/optim/nesterov_accelerated_gradient.h>
#include <datamunge/optim/detail/function_bridge.hpp>

namespace datamunge::optim {

NesterovAcceleratedGradient::NesterovAcceleratedGradient(NesterovAcceleratedGradientOptions options) : options_(options) {}

double NesterovAcceleratedGradient::optimize(DifferentiableFunction& function, std::vector<double>& coordinates) const {
  const datamunge_optim_NesterovAcceleratedGradientOptions options{options_.step_size, options_.momentum, options_.max_iterations, options_.tolerance};
  detail::FunctionBridge bridge(&coordinates);
  const auto table = bridge.differentiable(function);
  double value = 0.0;
  base::check(datamunge_optim_NesterovAcceleratedGradient_optimize(&options, &table, coordinates.data(), coordinates.size(), &value));
  return value;
}

} // namespace datamunge::optim
