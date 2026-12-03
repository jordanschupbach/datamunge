/// @file nadam.cpp
/// @brief Nadam: C++ wrapper over the C API in nadam.h.
#include <datamunge/optim/nadam.hpp>

#include <datamunge/optim/nadam.h>
#include <datamunge/optim/detail/function_bridge.hpp>

namespace datamunge::optim {

Nadam::Nadam(NadamOptions options) : options_(options) {}

double Nadam::optimize(DifferentiableFunction& function, std::vector<double>& coordinates) const {
  const datamunge_optim_NadamOptions options{options_.step_size, options_.beta1, options_.beta2, options_.epsilon, options_.max_iterations, options_.tolerance};
  detail::FunctionBridge bridge(&coordinates);
  const auto table = bridge.differentiable(function);
  double value = 0.0;
  base::check(datamunge_optim_Nadam_optimize(&options, &table, coordinates.data(), coordinates.size(), &value));
  return value;
}

} // namespace datamunge::optim
