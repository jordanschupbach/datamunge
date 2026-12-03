/// @file
/// @brief C++ API over the C implementation (datamunge/optim/discrete_distribution_search.h).

#include <datamunge/optim/discrete_distribution_search.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/optim/discrete_distribution_search.h>

namespace datamunge::optim {
/// @brief Callback trampoline over the borrowed objective.
namespace {

/// @brief Calls the C++ objective on a copy of the C point.
/// @param user The borrowed CategoricalObjective.
/// @param point Category per coordinate.
/// @param dimension Coordinate count.
/// @param loss Receives the loss.
/// @return DATAMUNGE_OK, or DATAMUNGE_RUNTIME_ERROR with the exception held for base::check().
datamunge_status objective_trampoline(void* user, const std::size_t* point, std::size_t dimension, double* loss) {
  return base::guard([&] {
    const CategoricalPoint copy(point, point + dimension);
    *loss = (*static_cast<const CategoricalObjective*>(user))(copy);
  });
}

} // namespace

DiscreteDistributionResult discrete_distribution_search(
    const CategoricalObjective& objective, const std::vector<std::size_t>& cardinalities,
    const DiscreteDistributionOptions& options) {
  const datamunge_optim_DiscreteDistributionOptions c_options{
      options.evaluations,       options.seed,
      static_cast<int>(options.method), options.population,
      options.elite_fraction,    options.learning_rate,
      options.mutation_probability, options.mutation_strength,
      options.virtual_population, options.maximum_parents,
      options.exploration};
  struct Owner {
    datamunge_optim_DiscreteDistributionResult c{}; ///< The C result.
    ~Owner() { datamunge_optim_DiscreteDistributionResult_free(&c); }
  } owner;
  base::check(datamunge_optim_discrete_distribution_search(
      objective ? objective_trampoline : nullptr, const_cast<CategoricalObjective*>(&objective),
      cardinalities.data(), cardinalities.size(), &c_options, &owner.c));
  const auto& c = owner.c;
  return {CategoricalPoint(c.point, c.point + c.dimension), c.value, c.evaluations};
}

} // namespace datamunge::optim
