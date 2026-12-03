/// @file acor.cpp
/// @brief ACOR wrapper over the C implementation (acor.h).
#include <datamunge/optim/acor.h>

#include <datamunge/optim/acor.hpp>
#include <datamunge/optim/detail/function_bridge.hpp>

namespace datamunge::optim {

ACOR::ACOR(ACOROptions options) : options_(options) {}

double ACOR::optimize(
    ArbitraryFunction&         function,
    std::vector<double>&       coordinates,
    const std::vector<double>& lower_bound,
    const std::vector<double>& upper_bound) const {
  const datamunge_optim_ACOROptions options{
      options_.archive_size,
      options_.samples_per_iteration,
      options_.locality,
      options_.convergence_speed,
      options_.max_iterations,
      options_.tolerance,
      options_.seed};
  detail::FunctionBridge bridge;
  const auto             table = bridge.arbitrary(function);
  double                 value = 0.0;
  base::check(datamunge_optim_ACOR_optimize(
      &options,
      &table,
      coordinates.data(),
      coordinates.size(),
      lower_bound.data(),
      lower_bound.size(),
      upper_bound.data(),
      upper_bound.size(),
      &value));
  return value;
}

} // namespace datamunge::optim
