/// @file saga.cpp
/// @brief SAGA: C++ wrapper over the C API in saga.h.
#include <datamunge/optim/saga.hpp>

#include <datamunge/optim/saga.h>
#include <datamunge/optim/detail/function_bridge.hpp>

namespace datamunge::optim {

SAGA::SAGA(SAGAOptions options) : options_(options) {}

double SAGA::optimize(DifferentiableSeparableFunction& function, std::vector<double>& coordinates) const {
  const datamunge_optim_SAGAOptions options{options_.step_size, options_.max_iterations, options_.tolerance, options_.seed};
  detail::FunctionBridge bridge(&coordinates);
  const auto table = bridge.differentiable_separable(function);
  double value = 0.0;
  base::check(datamunge_optim_SAGA_optimize(&options, &table, coordinates.data(), coordinates.size(), &value));
  return value;
}

} // namespace datamunge::optim
