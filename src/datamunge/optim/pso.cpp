/// @file pso.cpp
/// @brief PSO: C++ wrapper over the C API in pso.h.
#include <datamunge/optim/pso.hpp>

#include <datamunge/optim/pso.h>
#include <datamunge/optim/detail/function_bridge.hpp>

namespace datamunge::optim {

PSO::PSO(PSOOptions options) : options_(options) {}

double PSO::optimize(ArbitraryFunction& function, std::vector<double>& coordinates,
                       const std::vector<double>& lower_bound, const std::vector<double>& upper_bound) const {
  const int topology = options_.topology == "ring"     ? DATAMUNGE_OPTIM_PSO_RING
                       : options_.topology == "global" ? DATAMUNGE_OPTIM_PSO_GLOBAL
                                                       : -1; // rejected by the C code, in its validation order
  const int inertia = options_.inertia_strategy == "linear_decay" ? DATAMUNGE_OPTIM_PSO_LINEAR_DECAY
                      : options_.inertia_strategy == "constant"   ? DATAMUNGE_OPTIM_PSO_CONSTANT
                                                                  : -1;
  const datamunge_optim_PSOOptions options{options_.population_size, options_.max_iterations, options_.inertia_weight,
                                           options_.cognitive_coefficient, options_.social_coefficient, topology,
                                           options_.ring_neighbors, inertia, options_.final_inertia_weight,
                                           options_.tolerance, options_.seed};
  detail::FunctionBridge bridge(&coordinates);
  const auto table = bridge.arbitrary(function);
  double value = 0.0;
  base::check(datamunge_optim_PSO_optimize(&options, &table, coordinates.data(), coordinates.size(),
                                             lower_bound.data(), lower_bound.size(), upper_bound.data(),
                                             upper_bound.size(), &value));
  return value;
}

} // namespace datamunge::optim
