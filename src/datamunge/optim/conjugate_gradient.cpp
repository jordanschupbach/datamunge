/// @file conjugate_gradient.cpp
/// @brief ConjugateGradient wrapper over the C implementation (conjugate_gradient.h).
#include <datamunge/optim/conjugate_gradient.h>

#include <datamunge/optim/conjugate_gradient.hpp>
#include <datamunge/optim/detail/function_bridge.hpp>

namespace datamunge::optim {

ConjugateGradient::ConjugateGradient(ConjugateGradientOptions options) : options_(options) {}

double ConjugateGradient::optimize(
    DifferentiableFunction& function,
    std::vector<double>&    coordinates) const {
  const datamunge_optim_ConjugateGradientOptions options{
      options_.max_iterations,
      options_.tolerance,
      options_.armijo_c1,
      options_.backtracking_factor,
      options_.max_line_search_trials};
  detail::FunctionBridge bridge(&coordinates);
  const auto             table = bridge.differentiable(function);
  double                 value = 0.0;
  base::check(datamunge_optim_ConjugateGradient_optimize(
      &options, &table, coordinates.data(), coordinates.size(), &value));
  return value;
}

} // namespace datamunge::optim
