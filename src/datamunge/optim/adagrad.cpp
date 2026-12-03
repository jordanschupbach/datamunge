/// @file adagrad.cpp
/// @brief AdaGrad wrapper over the C implementation (adagrad.h).
#include <datamunge/optim/adagrad.h>

#include <datamunge/optim/adagrad.hpp>
#include <datamunge/optim/detail/function_bridge.hpp>

namespace datamunge::optim {

AdaGrad::AdaGrad(AdaGradOptions options) : options_(options) {}

double AdaGrad::optimize(DifferentiableFunction& function, std::vector<double>& coordinates) const {
  const datamunge_optim_AdaGradOptions options{
      options_.step_size, options_.epsilon, options_.max_iterations, options_.tolerance};
  detail::FunctionBridge bridge(&coordinates);
  const auto             table = bridge.differentiable(function);
  double                 value = 0.0;
  base::check(datamunge_optim_AdaGrad_optimize(
      &options, &table, coordinates.data(), coordinates.size(), &value));
  return value;
}

} // namespace datamunge::optim
