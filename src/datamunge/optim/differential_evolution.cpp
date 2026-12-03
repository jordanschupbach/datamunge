/// @file differential_evolution.cpp
/// @brief DifferentialEvolution wrapper over the C implementation (differential_evolution.h).
#include <datamunge/optim/differential_evolution.h>

#include <datamunge/optim/detail/function_bridge.hpp>
#include <datamunge/optim/differential_evolution.hpp>

namespace datamunge::optim {

DifferentialEvolution::DifferentialEvolution(DEOptions options) : options_(options) {}

double DifferentialEvolution::optimize(ArbitraryFunction& function, std::vector<double>& coordinates,
                                       const std::vector<double>& lower_bound,
                                       const std::vector<double>& upper_bound) const {
  const datamunge_optim_DEOptions options{options_.population_size,
                                          options_.max_generations,
                                          options_.differential_weight,
                                          options_.crossover_rate,
                                          base::text(options_.mutation_strategy),
                                          base::text(options_.crossover_strategy),
                                          options_.tolerance,
                                          options_.seed};
  detail::FunctionBridge bridge;
  const auto             table = bridge.arbitrary(function);
  double                 value = 0.0;
  base::check(datamunge_optim_DifferentialEvolution_optimize(&options, &table, coordinates.data(),
                                                             coordinates.size(), lower_bound.data(),
                                                             lower_bound.size(), upper_bound.data(),
                                                             upper_bound.size(), &value));
  return value;
}

} // namespace datamunge::optim
