/// @file lbfgs.cpp
/// @brief LBFGS: C++ wrapper over the C API in lbfgs.h.
#include <datamunge/optim/lbfgs.hpp>

#include <datamunge/optim/lbfgs.h>
#include <datamunge/optim/detail/function_bridge.hpp>

namespace datamunge::optim {

LBFGS::LBFGS(LBFGSOptions options) : options_(options) {}

double LBFGS::optimize(DifferentiableFunction& function, std::vector<double>& coordinates) const {
  const datamunge_optim_LBFGSOptions options{options_.max_iterations, options_.tolerance, options_.history_size, options_.armijo_c1, options_.wolfe_c2, options_.max_line_search_trials};
  detail::FunctionBridge bridge(&coordinates);
  const auto table = bridge.differentiable(function);
  double value = 0.0;
  base::check(datamunge_optim_LBFGS_optimize(&options, &table, coordinates.data(), coordinates.size(), &value));
  return value;
}

} // namespace datamunge::optim
