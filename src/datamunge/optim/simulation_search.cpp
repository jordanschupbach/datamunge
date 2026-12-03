/// @file
/// @brief Sequential screening, rank comparisons and adaptive replication ratios (wrapper over
///        simulation_search.h).

#include <datamunge/optim/simulation_search.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/optim/simulation_search.h>

namespace datamunge::optim {
/// @brief Callback trampoline over the borrowed std::function.
namespace {

/// @brief Scores one replication through the C++ objective.
datamunge_status simulation_trampoline(void* user, std::size_t candidate, std::uint64_t seed, double* out) {
  return base::guard([&] { *out = (*static_cast<const SimulationObjective*>(user))(candidate, seed); });
}

} // namespace

SimulationSearchResult simulation_search(const SimulationObjective& simulation, std::size_t candidates,
                                          const SimulationSearchOptions& options) {
  const datamunge_optim_SimulationSearchOptions c_options{options.evaluations,  options.seed,
                                                          static_cast<int>(options.method),
                                                          options.pilot,        options.alpha,
                                                          options.indifference, options.lower_loss,
                                                          options.upper_loss};
  datamunge_optim_SimulationSearchResult c{};
  base::check(datamunge_optim_simulation_search(simulation ? simulation_trampoline : nullptr,
                                                const_cast<SimulationObjective*>(&simulation), candidates, &c_options,
                                                &c));
  const struct Release {
    datamunge_optim_SimulationSearchResult* p; ///< Result to release.
    ~Release() { datamunge_optim_SimulationSearchResult_free(p); }
  } release{&c};
  SimulationSearchResult result;
  result.estimates.reserve(c.n_estimates);
  for (std::size_t i = 0; i < c.n_estimates; ++i)
    result.estimates.push_back({c.estimates[i].evaluations, c.estimates[i].mean, c.estimates[i].active != 0});
  if (c.has_selected) result.selected = c.selected;
  result.evaluations = c.evaluations;
  result.screened_to_one = c.screened_to_one != 0;
  return result;
}

} // namespace datamunge::optim
