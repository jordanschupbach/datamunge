/// @file
/// @brief EquiEnergySearch as a wrapper over the C implementation (equi_energy_search.h).

#include <datamunge/optim/equi_energy_search.h>

#include <datamunge/base/bridge.hpp>
#include <datamunge/optim/detail/function_bridge.hpp>
#include <datamunge/optim/equi_energy_search.hpp>

#include <utility>

namespace datamunge::optim {

EquiEnergySearch::EquiEnergySearch(EquiEnergyOptions options) : options_(std::move(options)) {}

EquiEnergyResult EquiEnergySearch::run(ArbitraryFunction& function, const std::vector<double>& start,
                                      const std::vector<double>& lower, const std::vector<double>& upper) const {
  const datamunge_optim_EquiEnergyOptions o{options_.evaluations,      options_.seed,
                                            options_.temperatures.data(), options_.temperatures.size(),
                                            options_.ring_width,       options_.jump_probability,
                                            options_.proposal_scale,   options_.history_capacity};
  detail::FunctionBridge           bridge;
  const auto                       table = bridge.arbitrary(function);
  std::vector<double>              best(start.size());
  datamunge_optim_EquiEnergyResult r{};
  base::check(datamunge_optim_EquiEnergySearch_run(&o, &table, start.data(), start.size(), lower.data(), lower.size(),
                                                   upper.data(), upper.size(), best.data(), &r));
  return {std::move(best), r.value, r.evaluations, r.jumps, r.accepted_jumps};
}

double EquiEnergySearch::optimize(ArbitraryFunction& function, std::vector<double>& coordinates,
                                 const std::vector<double>& lower, const std::vector<double>& upper) const {
  auto result = run(function, coordinates, lower, upper);
  coordinates = std::move(result.coordinates);
  return result.value;
}

} // namespace datamunge::optim
