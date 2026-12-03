/// @file amsgrad.cpp
/// @brief AMSGrad wrapper over the C implementation (amsgrad.h).
#include <datamunge/optim/amsgrad.h>

#include <datamunge/optim/amsgrad.hpp>
#include <datamunge/optim/detail/function_bridge.hpp>

namespace datamunge::optim {

AMSGrad::AMSGrad(AMSGradOptions options) : options_(options) {}

double AMSGrad::optimize(DifferentiableFunction& function, std::vector<double>& coordinates) const {
  const datamunge_optim_AMSGradOptions options{
      options_.step_size,
      options_.beta1,
      options_.beta2,
      options_.epsilon,
      options_.max_iterations,
      options_.tolerance};
  detail::FunctionBridge bridge(&coordinates);
  const auto             table = bridge.differentiable(function);
  double                 value = 0.0;
  base::check(datamunge_optim_AMSGrad_optimize(
      &options, &table, coordinates.data(), coordinates.size(), &value));
  return value;
}

} // namespace datamunge::optim
