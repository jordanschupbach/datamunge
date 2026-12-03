/// @file genetic_algorithm.cpp
/// @brief GeneticAlgorithm wrapper over the C implementation (genetic_algorithm.h).
#include <datamunge/optim/genetic_algorithm.h>

#include <datamunge/optim/detail/function_bridge.hpp>
#include <datamunge/optim/genetic_algorithm.hpp>

namespace datamunge::optim {

GeneticAlgorithm::GeneticAlgorithm(GAOptions options) : options_(options) {}

double GeneticAlgorithm::optimize(
    ArbitraryFunction&         function,
    std::vector<double>&       coordinates,
    const std::vector<double>& lower_bound,
    const std::vector<double>& upper_bound) const {
  const datamunge_optim_GAOptions options{
      options_.population_size,
      options_.max_generations,
      options_.crossover_rate,
      options_.mutation_rate,
      options_.mutation_std_dev,
      base::text(options_.selection_strategy),
      options_.tournament_size,
      base::text(options_.crossover_strategy),
      options_.blend_alpha,
      options_.elitism ? 1 : 0,
      options_.elite_count,
      options_.tolerance,
      options_.seed};
  detail::FunctionBridge bridge;
  const auto             table = bridge.arbitrary(function);
  double                 value = 0.0;
  base::check(datamunge_optim_GeneticAlgorithm_optimize(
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
