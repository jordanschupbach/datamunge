/// @file schreier_sims.cpp
/// @brief C++ wrappers over the C Schreier-Sims closure (schreier_sims.h).
#include <datamunge/algorithms/schreier_sims.h>
#include <datamunge/algorithms/schreier_sims.hpp>
#include <datamunge/base/bridge.hpp>

#include <stdexcept>
/// @brief Canonical checked native algorithm producers and owned outputs.
namespace datamunge::algorithms {
namespace {
/// @brief Convert a C group (orbit points in discovery order) to the C++ maps.
BSGS from_c(const datamunge_algorithms_BSGS& c) {
  BSGS        g;
  const auto  n = static_cast<std::size_t>(c.n);
  g.n           = c.n;
  g.order       = c.order;
  g.base.reserve(c.levels);
  g.transversal.reserve(c.levels);
  for (std::size_t i = 0; i < c.levels; ++i) {
    const auto& lv = c.level[i];
    g.base.push_back(lv.point);
    std::unordered_map<int, std::vector<int>> map;
    for (std::size_t k = 0; k < lv.orbit_size; ++k)
      map.emplace(lv.orbit[k], std::vector<int>(lv.representatives + k * n, lv.representatives + (k + 1) * n));
    g.transversal.push_back(std::move(map));
  }
  return g;
}
/// @brief Validate shape, flatten the generators and run the C closure.
SchreierSimsRun produce(
    int                                  n,
    const std::vector<std::vector<int>>& generators,
    const SchreierSimsOptions&           o,
    bool                                 capture) {
  const datamunge_algorithms_SchreierSimsOptions co{
      o.max_degree, o.max_generators, o.max_point_operations, o.max_trace_entries};
  datamunge_algorithms_SchreierSimsRun c{};
  if (n < 0 || (o.max_degree && static_cast<std::size_t>(n) > o.max_degree) ||
      (o.max_generators && generators.size() > o.max_generators))
    base::check(datamunge_algorithms_schreier_sims_run(n, nullptr, generators.size(), co, capture ? 1 : 0, &c));
  const auto       un = static_cast<std::size_t>(n);
  std::vector<int> flat;
  for (const auto& p : generators) {
    if (p.size() != un) // the C API takes n-point rows; a wrong length is not a bijection
      throw std::invalid_argument("Schreier-Sims: generator is not a bijection");
    flat.insert(flat.end(), p.begin(), p.end());
  }
  base::check(datamunge_algorithms_schreier_sims_run(n, flat.data(), generators.size(), co, capture ? 1 : 0, &c));
  struct Free {
    datamunge_algorithms_SchreierSimsRun* r;
    ~Free() { datamunge_algorithms_SchreierSimsRun_free(r); }
  } guard{&c};
  SchreierSimsRun out;
  out.group               = from_c(c.group);
  out.point_operations    = c.point_operations;
  out.compositions        = c.compositions;
  out.inversions          = c.inversions;
  out.orbit_builds        = c.orbit_builds;
  out.schreier_generators = c.schreier_generators;
  out.sifts               = c.sifts;
  out.discoveries.reserve(c.discoveries_size);
  for (std::size_t i = 0; i < c.discoveries_size; ++i) {
    const auto& d   = c.discoveries[i];
    const int*  rep = c.discovery_representatives + i * un;
    out.discoveries.push_back({d.level, d.generator_index, d.base, d.source, d.target, std::vector<int>(rep, rep + un)});
  }
  out.sift_steps.reserve(c.sift_steps_size);
  for (std::size_t i = 0; i < c.sift_steps_size; ++i) {
    const int* in  = c.sift_inputs + i * un;
    const int* res = c.sift_residues + i * un;
    out.sift_steps.push_back({c.sift_steps[i].start_level, c.sift_steps[i].failed_level, std::vector<int>(in, in + un),
                              std::vector<int>(res, res + un)});
  }
  return out;
}
} // namespace
SchreierSimsRun
schreier_sims_run(int n, const std::vector<std::vector<int>>& g, const SchreierSimsOptions& o) {
  return produce(n, g, o, false);
}
SchreierSimsRun
schreier_sims_trace(int n, const std::vector<std::vector<int>>& g, const SchreierSimsOptions& o) {
  return produce(n, g, o, true);
}
BSGS schreier_sims(int n, const std::vector<std::vector<int>>& g) {
  return schreier_sims_run(n, g).group;
}
std::vector<std::vector<int>> symmetric_group_generators(int n) {
  if (n < 2 || n > 64)
    base::check(datamunge_algorithms_symmetric_group_generators(n, nullptr, nullptr));
  std::vector<int> swap(n), cycle(n);
  base::check(datamunge_algorithms_symmetric_group_generators(n, swap.data(), cycle.data()));
  return {swap, cycle};
}
bool bsgs_contains(const BSGS& g, const std::vector<int>& p) {
  if (g.n < 0 || g.base.size() != g.transversal.size() || g.base.size() > static_cast<std::size_t>(g.n))
    throw std::invalid_argument("BSGS: shape");
  // Flatten each level in its map iteration order, so validation visits entries as before.
  const auto                                  n = static_cast<std::size_t>(g.n);
  std::vector<std::vector<int>>               orbits(g.base.size()), reps(g.base.size());
  std::vector<datamunge_algorithms_BSGSLevel> levels(g.base.size());
  for (std::size_t i = 0; i < g.base.size(); ++i) {
    for (const auto& [key, rep] : g.transversal[i]) {
      orbits[i].push_back(key);
      if (rep.size() == n)
        reps[i].insert(reps[i].end(), rep.begin(), rep.end());
      else
        reps[i].insert(reps[i].end(), n, -1); // not a bijection: "BSGS: representative"
    }
    levels[i] = {g.base[i], orbits[i].size(), orbits[i].data(), reps[i].data()};
  }
  const datamunge_algorithms_BSGS c{g.n, levels.size(), levels.data(), g.order};
  bool                            result = false;
  base::check(datamunge_algorithms_bsgs_contains(&c, p.data(), p.size(), &result));
  return result;
}
} // namespace datamunge::algorithms
