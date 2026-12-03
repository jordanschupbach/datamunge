/// @file coordinate_descent.cpp
/// @brief CoordinateDescent wrapper over the C implementation (coordinate_descent.h).
#include <datamunge/optim/coordinate_descent.h>

#include <datamunge/optim/coordinate_descent.hpp>
#include <datamunge/optim/detail/function_bridge.hpp>

namespace datamunge::optim {

CoordinateDescent::CoordinateDescent(CoordinateDescentOptions options) : options_(options) {}

double CoordinateDescent::optimize(
    DifferentiableFunction& function,
    std::vector<double>&    coordinates) const {
  const datamunge_optim_CoordinateDescentOptions options{
      options_.step_size,
      options_.max_iterations,
      options_.tolerance,
      options_.armijo_c1,
      options_.backtracking_factor,
      options_.max_line_search_trials};
  detail::FunctionBridge bridge(&coordinates);
  const auto             table = bridge.differentiable(function);
  double                 value = 0.0;
  base::check(datamunge_optim_CoordinateDescent_optimize(
      &options, &table, coordinates.data(), coordinates.size(), &value));
  return value;
}

} // namespace datamunge::optim
