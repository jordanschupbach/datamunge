/// @file
/// @brief ParticleSwarmSearch and binary_particle_swarm as wrappers over the C implementation
///        (particle_swarm_variants.h).

#include <datamunge/optim/particle_swarm_variants.h>

#include <datamunge/base/bridge.hpp>
#include <datamunge/optim/detail/function_bridge.hpp>
#include <datamunge/optim/particle_swarm_variants.hpp>

namespace datamunge::optim {
/// @brief Callback trampoline over the borrowed categorical objective.
namespace {

/// @brief Calls the C++ objective on a copy of the C bit vector.
/// @param user The borrowed CategoricalObjective.
/// @param point Bit per coordinate.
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

ParticleSwarmSearch::ParticleSwarmSearch(ParticleSwarmSearchOptions options) : options_(options) {}

double ParticleSwarmSearch::optimize(ArbitraryFunction& function, std::vector<double>& coordinates,
                                    const std::vector<double>& lower,
                                    const std::vector<double>& upper) const {
  datamunge_optim_ParticleSwarmSearchOptions o{};
  o.evaluations    = options_.evaluations;
  o.seed           = options_.seed;
  o.rule           = static_cast<datamunge_optim_ParticleSwarmRule>(options_.rule);
  o.population     = options_.population;
  o.inertia        = options_.inertia;
  o.attraction     = options_.attraction;
  o.velocity_limit = options_.velocity_limit;
  o.ring_radius    = options_.ring_radius;
  o.refresh_after  = options_.refresh_after;
  detail::FunctionBridge bridge;
  const auto             table = bridge.arbitrary(function);
  double                 value = 0.0;
  base::check(datamunge_optim_ParticleSwarmSearch_optimize(&o, &table, coordinates.data(), coordinates.size(),
                                                           lower.data(), lower.size(), upper.data(), upper.size(),
                                                           &value));
  return value;
}

DiscreteDistributionResult binary_particle_swarm(const CategoricalObjective& objective,
                                                  std::size_t dimension,
                                                  const BinarySwarmOptions& options) {
  const datamunge_optim_BinarySwarmOptions o{options.evaluations, options.seed,   options.population,
                                             options.inertia,     options.cognitive, options.social,
                                             options.velocity_limit};
  struct Owner {
    datamunge_optim_DiscreteDistributionResult c{}; ///< The C result.
    ~Owner() { datamunge_optim_DiscreteDistributionResult_free(&c); }
  } owner;
  base::check(datamunge_optim_binary_particle_swarm(objective ? objective_trampoline : nullptr,
                                                    const_cast<CategoricalObjective*>(&objective), dimension, &o,
                                                    &owner.c));
  const auto& c = owner.c;
  return {CategoricalPoint(c.point, c.point + c.dimension), c.value, c.evaluations};
}

} // namespace datamunge::optim
