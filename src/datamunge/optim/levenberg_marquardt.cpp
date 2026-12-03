/// @file levenberg_marquardt.cpp
/// @brief LevenbergMarquardt: C++ wrapper over the C API in levenberg_marquardt.h.
#include <datamunge/optim/levenberg_marquardt.hpp>

#include <datamunge/optim/levenberg_marquardt.h>
#include <datamunge/optim/detail/function_bridge.hpp>

namespace datamunge::optim {

LevenbergMarquardt::LevenbergMarquardt(LevenbergMarquardtOptions options) : options_(options) {}

double LevenbergMarquardt::optimize(ResidualFunction& function, std::vector<double>& coordinates) const {
  const datamunge_optim_LevenbergMarquardtOptions options{options_.initial_damping, options_.max_iterations, options_.tolerance};
  detail::FunctionBridge bridge(&coordinates);
  const auto table = bridge.residual(function);
  double value = 0.0;
  base::check(datamunge_optim_LevenbergMarquardt_optimize(&options, &table, coordinates.data(), coordinates.size(), &value));
  return value;
}

} // namespace datamunge::optim
