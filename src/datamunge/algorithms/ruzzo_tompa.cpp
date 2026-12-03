/// @file ruzzo_tompa.cpp
/// @brief C++ wrappers over the C widened-prefix Ruzzo-Tompa producer (ruzzo_tompa.h).
#include <datamunge/algorithms/ruzzo_tompa.h>
#include <datamunge/algorithms/ruzzo_tompa.hpp>
#include <datamunge/base/bridge.hpp>
/// @brief Canonical scored-sequence implementation.
namespace datamunge::algorithms {
namespace {
/// @brief Run the C producer and convert the owned result.
RuzzoRun solve(const std::vector<double>& scores, const RuzzoOptions& o, bool capture) {
  datamunge_algorithms_RuzzoRun c{};
  base::check(datamunge_algorithms_ruzzo_tompa_run(
      scores.data(), scores.size(), {o.max_values, o.max_comparisons, o.max_trace_entries}, capture ? 1 : 0, &c));
  struct Free {
    datamunge_algorithms_RuzzoRun* r;
    ~Free() { datamunge_algorithms_RuzzoRun_free(r); }
  } guard{&c};
  RuzzoRun out;
  out.segments.reserve(c.segments_size);
  for (std::size_t i = 0; i < c.segments_size; ++i)
    out.segments.push_back({c.segments[i].begin, c.segments[i].end, c.segments[i].score});
  out.values          = c.values;
  out.positive_seeds  = c.positive_seeds;
  out.comparisons     = c.comparisons;
  out.absorbed        = c.absorbed;
  out.peak_candidates = c.peak_candidates;
  out.steps.reserve(c.steps_size);
  for (std::size_t i = 0; i < c.steps_size; ++i) {
    const auto& s = c.steps[i];
    RuzzoStep   e{s.input_index, s.prefix_before, s.prefix_after, s.seeded, s.comparisons, s.absorbed, {}};
    e.candidates.reserve(s.candidates_size);
    for (std::size_t k = 0; k < s.candidates_size; ++k) {
      const auto& x = c.step_candidates[s.candidates_offset + k];
      e.candidates.push_back({x.begin, x.end, x.score});
    }
    out.steps.push_back(std::move(e));
  }
  return out;
}
} // namespace
RuzzoRun ruzzo_tompa_run(const std::vector<double>& s, const RuzzoOptions& o) {
  return solve(s, o, false);
}
RuzzoRun ruzzo_tompa_trace(const std::vector<double>& s, const RuzzoOptions& o) {
  return solve(s, o, true);
}
std::vector<ScoringSegment> ruzzo_tompa(const std::vector<double>& s) {
  return solve(s, {}, false).segments;
}
std::vector<double> ruzzo_alternating_scores(std::size_t positive_count) {
  if (positive_count > 500000)
    base::check(datamunge_algorithms_ruzzo_alternating_scores(positive_count, nullptr));
  if (!positive_count)
    return {};
  std::vector<double> values(2 * positive_count - 1);
  base::check(datamunge_algorithms_ruzzo_alternating_scores(positive_count, values.data()));
  return values;
}
} // namespace datamunge::algorithms
