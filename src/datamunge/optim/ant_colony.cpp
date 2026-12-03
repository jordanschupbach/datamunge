/// @file
/// @brief C++ wrappers over the C ant-colony API (ant_colony.h, pareto_ant_colony.h).

#include <datamunge/optim/ant_colony.h>
#include <datamunge/optim/ant_colony.hpp>
#include <datamunge/optim/pareto_ant_colony.h>
#include <datamunge/optim/pareto_ant_colony.hpp>

#include <datamunge/base/bridge.hpp>

#include <vector>

namespace datamunge::optim {

static_assert(static_cast<int>(AntColonyPolicy::ant_system) == DATAMUNGE_OPTIM_ANT_COLONY_POLICY_ANT_SYSTEM);
static_assert(static_cast<int>(AntColonyPolicy::ant_colony_system) ==
              DATAMUNGE_OPTIM_ANT_COLONY_POLICY_ANT_COLONY_SYSTEM);
static_assert(static_cast<int>(AntColonyPolicy::max_min) == DATAMUNGE_OPTIM_ANT_COLONY_POLICY_MAX_MIN);
static_assert(static_cast<int>(AntColonyPolicy::rank_based) == DATAMUNGE_OPTIM_ANT_COLONY_POLICY_RANK_BASED);
static_assert(static_cast<int>(AntColonyPolicy::elitist) == DATAMUNGE_OPTIM_ANT_COLONY_POLICY_ELITIST);

/// @brief Matrix conversion for the C API.
namespace {

/// @brief Row pointers and lengths of a borrowed matrix.
struct Rows {
  std::vector<const double*> data;  ///< Row pointers.
  std::vector<std::size_t>   sizes; ///< Row lengths.
  /// @brief Views @p m.
  explicit Rows(const std::vector<std::vector<double>>& m) {
    data.reserve(m.size());
    sizes.reserve(m.size());
    for (const auto& row : m) {
      data.push_back(row.data());
      sizes.push_back(row.size());
    }
  }
};

} // namespace

AntColonyResult ant_colony_tour(const std::vector<std::vector<double>>& distances,
                               const AntColonyOptions& options) {
  const Rows                       rows(distances);
  datamunge_optim_AntColonyOptions o{};
  o.evaluations     = options.evaluations;
  o.ants            = options.ants;
  o.seed            = options.seed;
  o.policy          = static_cast<datamunge_optim_AntColonyPolicy>(options.policy);
  o.alpha           = options.alpha;
  o.beta            = options.beta;
  o.evaporation     = options.evaporation;
  o.exploitation    = options.exploitation;
  o.local_decay     = options.local_decay;
  o.rank_count      = options.rank_count;
  o.elite_weight    = options.elite_weight;
  o.min_trail_ratio = options.min_trail_ratio;
  o.restart_after   = options.restart_after;
  datamunge_optim_AntColonyResult r{};
  base::check(datamunge_optim_ant_colony_tour(rows.data.data(), rows.sizes.data(), distances.size(), &o, &r));
  struct Guard {
    datamunge_optim_AntColonyResult* p;
    ~Guard() { datamunge_optim_AntColonyResult_free(p); }
  } guard{&r};
  return {std::vector<std::size_t>(r.tour, r.tour + r.size), r.length, r.evaluations, r.restarts};
}

ParetoAntResult pareto_ant_colony_tour(const std::vector<std::vector<std::vector<double>>>& costs,
                                      const ParetoAntOptions& options) {
  std::vector<Rows>                rows;
  std::vector<const double* const*> data;
  std::vector<const std::size_t*>  sizes;
  std::vector<std::size_t>         counts;
  rows.reserve(costs.size());
  data.reserve(costs.size());
  sizes.reserve(costs.size());
  counts.reserve(costs.size());
  for (const auto& matrix : costs) {
    rows.emplace_back(matrix);
    data.push_back(rows.back().data.data());
    sizes.push_back(rows.back().sizes.data());
    counts.push_back(matrix.size());
  }
  datamunge_optim_ParetoAntOptions o{};
  o.evaluations = options.evaluations;
  o.seed        = options.seed;
  o.ants        = options.ants;
  o.capacity    = options.capacity;
  o.alpha       = options.alpha;
  o.beta        = options.beta;
  o.evaporation = options.evaporation;
  datamunge_optim_ParetoAntResult r{};
  base::check(datamunge_optim_pareto_ant_colony_tour(data.data(), sizes.data(), counts.data(), costs.size(), &o, &r));
  struct Guard {
    datamunge_optim_ParetoAntResult* p;
    ~Guard() { datamunge_optim_ParetoAntResult_free(p); }
  } guard{&r};
  ParetoAntResult result{{}, r.evaluations};
  result.front.reserve(r.count);
  for (std::size_t i = 0; i < r.count; ++i)
    result.front.push_back({std::vector<std::size_t>(r.tours + i * r.cities, r.tours + (i + 1) * r.cities),
                            std::vector<double>(r.objectives + i * r.m, r.objectives + (i + 1) * r.m)});
  return result;
}

} // namespace datamunge::optim
