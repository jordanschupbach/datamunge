/// @file randomized_block_coordinate_descent.cpp
/// @brief RandomizedBlockCoordinateDescent: C++ wrapper over the C API in randomized_block_coordinate_descent.h.
#include <datamunge/optim/randomized_block_coordinate_descent.hpp>

#include <datamunge/optim/randomized_block_coordinate_descent.h>
#include <datamunge/optim/detail/function_bridge.hpp>

namespace datamunge::optim {

RandomizedBlockCoordinateDescent::RandomizedBlockCoordinateDescent(RandomizedBlockCoordinateDescentOptions options) : options_(options) {}

double RandomizedBlockCoordinateDescent::optimize(DifferentiableFunction& function, std::vector<double>& coordinates) const {
  const datamunge_optim_RandomizedBlockCoordinateDescentOptions options{options_.block_size, options_.step_size, options_.max_iterations, options_.tolerance, options_.armijo_c1, options_.backtracking_factor, options_.max_line_search_trials, options_.seed};
  detail::FunctionBridge bridge(&coordinates);
  const auto table = bridge.differentiable(function);
  double value = 0.0;
  base::check(datamunge_optim_RandomizedBlockCoordinateDescent_optimize(&options, &table, coordinates.data(), coordinates.size(), &value));
  return value;
}

} // namespace datamunge::optim
