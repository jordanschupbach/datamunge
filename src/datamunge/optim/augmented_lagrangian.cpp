/// @file augmented_lagrangian.cpp
/// @brief AugmentedLagrangian wrapper over the C implementation (augmented_lagrangian.h).
#include <datamunge/optim/augmented_lagrangian.h>

#include <datamunge/optim/augmented_lagrangian.hpp>
#include <datamunge/optim/detail/function_bridge.hpp>

namespace datamunge::optim {

AugmentedLagrangian::AugmentedLagrangian(AugmentedLagrangianOptions options) : options_(options) {}

double AugmentedLagrangian::optimize(
    EqualityConstrainedFunction& function,
    std::vector<double>&         coordinates) const {
  const datamunge_optim_AugmentedLagrangianOptions options{
      options_.step_size,
      options_.initial_penalty,
      options_.max_outer_iterations,
      options_.inner_iterations,
      options_.tolerance};
  detail::FunctionBridge bridge(&coordinates);
  const auto             table = bridge.equality(function);
  double                 value = 0.0;
  base::check(datamunge_optim_AugmentedLagrangian_optimize(
      &options, &table, coordinates.data(), coordinates.size(), &value));
  return value;
}

} // namespace datamunge::optim
