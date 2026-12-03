/// @file sgd.cpp
/// @brief SGD: C++ wrapper over the C API in sgd.h.
#include <datamunge/optim/sgd.hpp>

#include <datamunge/optim/sgd.h>
#include <datamunge/optim/detail/function_bridge.hpp>

namespace datamunge::optim {

SGD::SGD(SGDOptions options) : options_(options) {}

double SGD::optimize(DifferentiableSeparableFunction& function, std::vector<double>& coordinates) const {
  const datamunge_optim_SGDOptions options{options_.step_size, options_.max_epochs, options_.batch_size, options_.tolerance, options_.shuffle ? 1 : 0, options_.seed};
  detail::FunctionBridge bridge(&coordinates);
  const auto table = bridge.differentiable_separable(function);
  double value = 0.0;
  base::check(datamunge_optim_SGD_optimize(&options, &table, coordinates.data(), coordinates.size(), &value));
  return value;
}

} // namespace datamunge::optim
