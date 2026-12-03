/// @file estimation_of_distribution.cpp
/// @brief EstimationOfDistribution wrapper over the C implementation
/// (estimation_of_distribution.h).
#include <datamunge/optim/estimation_of_distribution.h>

#include <datamunge/optim/detail/function_bridge.hpp>
#include <datamunge/optim/estimation_of_distribution.hpp>

namespace datamunge::optim {

EstimationOfDistribution::EstimationOfDistribution(EstimationOfDistributionOptions options)
    : options_(options) {}

double EstimationOfDistribution::optimize(
    ArbitraryFunction&         function,
    std::vector<double>&       coordinates,
    const std::vector<double>& lower_bound,
    const std::vector<double>& upper_bound) const {
  const datamunge_optim_EstimationOfDistributionOptions options{
      options_.population_size,
      options_.selection_ratio,
      options_.initial_std_dev,
      options_.covariance_regularization,
      options_.max_generations,
      options_.tolerance,
      options_.seed};
  detail::FunctionBridge bridge;
  const auto             table = bridge.arbitrary(function);
  double                 value = 0.0;
  base::check(datamunge_optim_EstimationOfDistribution_optimize(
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
