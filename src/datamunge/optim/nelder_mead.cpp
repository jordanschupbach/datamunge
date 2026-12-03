/// @file nelder_mead.cpp
/// @brief NelderMead: C++ wrapper over the C API in nelder_mead.h.
#include <datamunge/optim/nelder_mead.hpp>

#include <datamunge/optim/nelder_mead.h>
#include <datamunge/optim/detail/function_bridge.hpp>

namespace datamunge::optim {

NelderMead::NelderMead(NelderMeadOptions options) : options_(options) {}

double NelderMead::optimize(ArbitraryFunction& function, std::vector<double>& coordinates) const {
  const datamunge_optim_NelderMeadOptions options{options_.initial_simplex_scale, options_.reflection, options_.expansion, options_.contraction, options_.shrink, options_.max_iterations, options_.tolerance};
  detail::FunctionBridge bridge(&coordinates);
  const auto table = bridge.arbitrary(function);
  double value = 0.0;
  base::check(datamunge_optim_NelderMead_optimize(&options, &table, coordinates.data(), coordinates.size(), &value));
  return value;
}

} // namespace datamunge::optim
