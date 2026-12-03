/// @file
/// @brief AnnealingSearch as a wrapper over the C implementation (annealing_search.h).

#include <datamunge/optim/annealing_search.h>

#include <datamunge/base/bridge.hpp>
#include <datamunge/optim/annealing_search.hpp>
#include <datamunge/optim/detail/function_bridge.hpp>

namespace datamunge::optim {

AnnealingSearch::AnnealingSearch(AnnealingSearchOptions options) : options_(options) {}

double AnnealingSearch::optimize(ArbitraryFunction& function, std::vector<double>& coordinates,
                                 const std::vector<double>& lower,
                                 const std::vector<double>& upper) const {
  datamunge_optim_AnnealingSearchOptions o{};
  o.evaluations        = options_.evaluations;
  o.seed               = options_.seed;
  o.method             = static_cast<datamunge_optim_AnnealingMethod>(options_.method);
  o.temperature        = options_.temperature;
  o.proposal_scale     = options_.proposal_scale;
  o.cooling            = options_.cooling;
  o.patience           = options_.patience;
  o.restart_every      = options_.restart_every;
  o.tunneling_strength = options_.tunneling_strength;
  o.visiting_q         = options_.visiting_q;
  o.acceptance_q       = options_.acceptance_q;
  o.vfsa_cooling       = options_.vfsa_cooling;
  o.reanneal_every     = options_.reanneal_every;
  o.probe_distance     = options_.probe_distance;
  detail::FunctionBridge bridge;
  const auto             table = bridge.arbitrary(function);
  double                 value = 0.0;
  base::check(datamunge_optim_AnnealingSearch_optimize(&o, &table, coordinates.data(), coordinates.size(),
                                                       lower.data(), lower.size(), upper.data(), upper.size(),
                                                       &value));
  return value;
}

} // namespace datamunge::optim
