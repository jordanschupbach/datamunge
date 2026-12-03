/// @file tournament_selection.cpp
/// @brief Tournament selection (wrapper over datamunge/algorithms/tournament_selection.h).
#include <datamunge/algorithms/tournament_selection.hpp>

#include <datamunge/algorithms/tournament_selection.h>
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {
namespace {
/// @brief Run the C producer and convert its result.
TournamentRun execute(const std::vector<double>& fitness, int n, int k, std::uint64_t seed, const TournamentOptions& o,
                      bool capture) {
  const datamunge_algorithms_TournamentOptions co{o.max_population, o.max_picks, o.max_contestants, o.max_records};
  datamunge_algorithms_TournamentRun c{};
  base::check(datamunge_algorithms_tournament_run(fitness.data(), fitness.size(), n, k, seed, &co, capture ? 1 : 0,
                                                  &c));
  struct Guard {
    datamunge_algorithms_TournamentRun* p;
    ~Guard() { datamunge_algorithms_TournamentRun_free(p); }
  } guard{&c};
  TournamentRun r;
  r.indices.assign(c.indices, c.indices + c.pick_count);
  r.counts.assign(c.counts, c.counts + c.population);
  r.contestant_counts.assign(c.contestant_counts, c.contestant_counts + c.population);
  r.random_words = c.random_words;
  r.comparisons  = c.comparisons;
  r.steps.reserve(c.step_count);
  for (std::size_t i = 0; i < c.step_count; ++i) {
    const auto& s = c.steps[i];
    r.steps.push_back({s.pick, s.round, s.raw_word, s.candidate, s.before, s.after});
  }
  return r;
}
} // namespace
TournamentRun tournament_run(
    const std::vector<double>& fitness,
    int                        n,
    int                        k,
    std::uint64_t              seed,
    const TournamentOptions&   options) {
  return execute(fitness, n, k, seed, options, false);
}
TournamentRun tournament_trace(
    const std::vector<double>& fitness,
    int                        n,
    int                        k,
    std::uint64_t              seed,
    const TournamentOptions&   options) {
  return execute(fitness, n, k, seed, options, true);
}
std::vector<std::size_t>
tournament_sample(const std::vector<double>& fitness, int n, int k, std::uint64_t seed) {
  return tournament_run(fitness, n, k, seed).indices;
}
} // namespace datamunge::algorithms
