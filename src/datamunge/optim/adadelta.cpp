/// @file adadelta.cpp
/// @brief AdaDelta wrapper over the C implementation (adadelta.h).
#include <datamunge/optim/adadelta.h>

#include <datamunge/optim/adadelta.hpp>
#include <datamunge/optim/detail/function_bridge.hpp>

namespace datamunge::optim {

AdaDelta::AdaDelta(AdaDeltaOptions options) : options_(options) {}

double AdaDelta::optimize(DifferentiableFunction& function, std::vector<double>& coordinates)
    const {
  const datamunge_optim_AdaDeltaOptions options{
      options_.decay_rate, options_.epsilon, options_.max_iterations, options_.tolerance};
  detail::FunctionBridge bridge(&coordinates);
  const auto             table = bridge.differentiable(function);
  double                 value = 0.0;
  base::check(datamunge_optim_AdaDelta_optimize(
      &options, &table, coordinates.data(), coordinates.size(), &value));
  return value;
}

} // namespace datamunge::optim
