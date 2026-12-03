/// @file svrg.cpp
/// @brief SVRG: C++ wrapper over the C API in svrg.h.
#include <datamunge/optim/svrg.hpp>

#include <datamunge/optim/svrg.h>
#include <datamunge/optim/detail/function_bridge.hpp>

namespace datamunge::optim {

SVRG::SVRG(SVRGOptions options) : options_(options) {}

double SVRG::optimize(DifferentiableSeparableFunction& function, std::vector<double>& coordinates) const {
  const datamunge_optim_SVRGOptions options{options_.step_size, options_.max_epochs, options_.inner_iterations, options_.tolerance, options_.seed};
  detail::FunctionBridge bridge(&coordinates);
  const auto table = bridge.differentiable_separable(function);
  double value = 0.0;
  base::check(datamunge_optim_SVRG_optimize(&options, &table, coordinates.data(), coordinates.size(), &value));
  return value;
}

} // namespace datamunge::optim
