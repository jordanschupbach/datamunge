/// @file gradient_descent.cpp
/// @brief GradientDescent wrapper over the C implementation (gradient_descent.h).
#include <datamunge/optim/gradient_descent.h>

#include <datamunge/optim/detail/function_bridge.hpp>
#include <datamunge/optim/gradient_descent.hpp>

namespace datamunge::optim {

GradientDescent::GradientDescent(GradientDescentOptions options) : options_(options) {}

double GradientDescent::optimize(DifferentiableFunction& function, std::vector<double>& coordinates)
    const {
  const datamunge_optim_GradientDescentOptions options{
      options_.step_size, options_.momentum, options_.max_iterations, options_.tolerance};
  detail::FunctionBridge bridge(&coordinates);
  const auto             table = bridge.differentiable(function);
  double                 value = 0.0;
  base::check(datamunge_optim_GradientDescent_optimize(
      &options, &table, coordinates.data(), coordinates.size(), &value));
  return value;
}

} // namespace datamunge::optim
