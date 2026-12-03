/// @file discrete_genetic_search.cpp
/// @brief discrete_genetic_search wrapper over the C implementation (discrete_genetic_search.h).
#include <datamunge/optim/discrete_genetic_search.h>

#include <datamunge/base/bridge.hpp>
#include <datamunge/optim/discrete_genetic_search.hpp>

namespace datamunge::optim {
/// @brief Callback state for the C objective.
namespace {

/// @brief The borrowed objective and a reused point buffer.
struct Objective {
  const CategoricalObjective* function; ///< Borrowed objective.
  CategoricalPoint            point;    ///< Point passed to the objective.
};

/// @brief C objective trampoline (exceptions are rethrown by base::check).
datamunge_status evaluate(void* user, const std::size_t* point, std::size_t size, double* value) {
  auto& state = *static_cast<Objective*>(user);
  return base::guard([&] {
    state.point.assign(point, point + size);
    *value = (*state.function)(state.point);
  });
}

} // namespace

DiscreteDistributionResult discrete_genetic_search(
    const CategoricalObjective&   objective,
    std::size_t                   dimensions,
    const DiscreteGeneticOptions& options) {
  const datamunge_optim_DiscreteGeneticOptions c_options{
      options.evaluations,
      options.seed,
      static_cast<int>(options.encoding),
      options.population,
      options.tournament,
      options.crossover,
      options.mutation,
      options.inversion,
      options.steady_state ? 1 : 0,
      options.islands,
      options.migration_interval};
  Objective                             state{&objective, {}};
  datamunge_optim_DiscreteGeneticResult result{};
  base::check(datamunge_optim_discrete_genetic_search(
      objective ? &evaluate : nullptr, &state, dimensions, &c_options, &result));
  const base::CBuffer<std::size_t> owned(result.point);
  return {
      CategoricalPoint(result.point, result.point + result.size), result.value, result.evaluations};
}

} // namespace datamunge::optim
