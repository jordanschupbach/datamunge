/// @file stochastic_universal_sampling.cpp
/// @brief Stochastic universal sampling (wrapper over datamunge/algorithms/stochastic_universal_sampling.h).
#include <datamunge/algorithms/stochastic_universal_sampling.hpp>

#include <datamunge/algorithms/stochastic_universal_sampling.h>
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {
namespace {
/// @brief Run the C producer and convert its result.
SUSRun run(const std::vector<double>& fitness, int requested, std::uint64_t seed, const SUSOptions& o, bool capture) {
  const datamunge_algorithms_SUSOptions co{o.max_population, o.max_picks, o.max_records};
  datamunge_algorithms_SUSRun c{};
  base::check(datamunge_algorithms_sus_run(fitness.data(), fitness.size(), requested, seed, &co, capture ? 1 : 0, &c));
  struct Guard {
    datamunge_algorithms_SUSRun* p;
    ~Guard() { datamunge_algorithms_SUSRun_free(p); }
  } guard{&c};
  SUSRun r;
  r.indices.assign(c.indices, c.indices + c.pick_count);
  r.counts.assign(c.counts, c.counts + c.population);
  r.cumulative.assign(c.cumulative, c.cumulative + c.population);
  r.expected.assign(c.expected, c.expected + c.population);
  r.unit_offset       = c.unit_offset;
  r.spacing           = c.spacing;
  r.random_words      = c.random_words;
  r.boundary_advances = c.boundary_advances;
  r.pointers.reserve(c.pointer_count);
  for (std::size_t i = 0; i < c.pointer_count; ++i)
    r.pointers.push_back({c.pointers[i].pick, c.pointers[i].position, c.pointers[i].selected});
  return r;
}
} // namespace
SUSRun sus_run(const std::vector<double>& w, int n, std::uint64_t seed, const SUSOptions& o) {
  return run(w, n, seed, o, false);
}
SUSRun sus_trace(const std::vector<double>& w, int n, std::uint64_t seed, const SUSOptions& o) {
  return run(w, n, seed, o, true);
}
std::vector<std::size_t>
stochastic_universal_sampling(const std::vector<double>& w, int n, std::uint64_t seed) {
  return sus_run(w, n, seed).indices;
}
} // namespace datamunge::algorithms
