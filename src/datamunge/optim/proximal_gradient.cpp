/// @file proximal_gradient.cpp
/// @brief ProximalGradient: C++ wrapper over the C API in proximal_gradient.h.
#include <datamunge/optim/proximal_gradient.hpp>

#include <datamunge/optim/proximal_gradient.h>
#include <datamunge/optim/detail/function_bridge.hpp>

namespace datamunge::optim {

ProximalGradient::ProximalGradient(ProximalGradientOptions options) : options_(options) {}

double ProximalGradient::optimize(ProximalFunction& function, std::vector<double>& coordinates) const {
  const datamunge_optim_ProximalGradientOptions options{options_.step_size, options_.max_iterations, options_.tolerance};
  detail::FunctionBridge bridge(&coordinates);
  const auto table = bridge.proximal(function);
  double value = 0.0;
  base::check(datamunge_optim_ProximalGradient_optimize(&options, &table, coordinates.data(), coordinates.size(), &value));
  return value;
}

} // namespace datamunge::optim
