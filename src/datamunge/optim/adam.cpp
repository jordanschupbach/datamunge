/// @file adam.cpp
/// @brief Adam wrapper over the C implementation (adam.h).
#include <datamunge/optim/adam.h>

#include <datamunge/optim/adam.hpp>
#include <datamunge/optim/detail/function_bridge.hpp>

namespace datamunge::optim {

Adam::Adam(AdamOptions options) : options_(options) {}

double Adam::optimize(DifferentiableFunction& function, std::vector<double>& coordinates) const {
  const datamunge_optim_AdamOptions options{
      options_.step_size,
      options_.beta1,
      options_.beta2,
      options_.epsilon,
      options_.max_iterations,
      options_.tolerance};
  detail::FunctionBridge bridge(&coordinates);
  const auto             table = bridge.differentiable(function);
  double                 value = 0.0;
  base::check(datamunge_optim_Adam_optimize(
      &options, &table, coordinates.data(), coordinates.size(), &value));
  return value;
}

} // namespace datamunge::optim
