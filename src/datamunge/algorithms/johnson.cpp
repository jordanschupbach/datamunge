/// @file johnson.cpp
/// @brief C++ wrapper over the C Johnson kernel (johnson.h).
#include <datamunge/algorithms/johnson.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
static_assert(sizeof(JohnsonEvent) == sizeof(datamunge_algorithms_JohnsonEvent),
              "JohnsonEvent layout must match the C record (event ceiling uses its size)");
/// @brief Copies C++ edge tuples into C edges.
std::vector<datamunge_algorithms_WeightedEdge> to_c(const std::vector<WeightedEdge>& edges) {
  std::vector<datamunge_algorithms_WeightedEdge> ce;
  ce.reserve(edges.size());
  for (const auto& [u, v, w] : edges) ce.push_back({u, v, w});
  return ce;
}
/// @brief Converts C++ options.
datamunge_algorithms_JohnsonOptions convert(const JohnsonOptions& o) {
  return {o.max_input_records, o.max_distance_cells, o.max_events};
}
/// @brief Converts a C analysis (not released here).
JohnsonAnalysis convert(const datamunge_algorithms_JohnsonAnalysis& c) {
  JohnsonAnalysis a;
  const std::size_t n = c.result.n;
  a.result.distance.reserve(n);
  for (std::size_t s = 0; s < n; ++s)
    a.result.distance.emplace_back(c.result.distance + s * n, c.result.distance + (s + 1) * n);
  a.result.has_negative_cycle = c.result.has_negative_cycle;
  if (n) a.potentials.assign(c.potentials, c.potentials + n);
  if (c.reduced_count) a.reduced_weights.assign(c.reduced_weights, c.reduced_weights + c.reduced_count);
  const auto& w = c.work;
  a.work = {w.matrix_cells,    w.potential_passes, w.potential_checks, w.potential_updates,
            w.reweighted_edges, w.heap_pushes,      w.heap_pops,        w.stale_pops,
            w.dijkstra_checks, w.dijkstra_updates, w.restored_cells};
  return a;
}
} // namespace
JohnsonAllPairsResult johnson_all_pairs_shortest_paths(std::size_t n, const std::vector<WeightedEdge>& edges) {
  return johnson_analyze(n, edges, {0, 0, 0}).result;
}
JohnsonAnalysis johnson_analyze(std::size_t n, const std::vector<WeightedEdge>& edges, JohnsonOptions o) {
  const auto ce = to_c(edges);
  datamunge_algorithms_JohnsonAnalysis c{};
  base::check(datamunge_algorithms_johnson_analyze(n, ce.data(), ce.size(), convert(o), &c));
  struct Guard {
    datamunge_algorithms_JohnsonAnalysis* p;
    ~Guard() { datamunge_algorithms_JohnsonAnalysis_free(p); }
  } guard{&c};
  return convert(c);
}
JohnsonTrace johnson_trace(std::size_t n, const std::vector<WeightedEdge>& edges, JohnsonOptions o) {
  const auto ce = to_c(edges);
  datamunge_algorithms_JohnsonTrace c{};
  base::check(datamunge_algorithms_johnson_trace(n, ce.data(), ce.size(), convert(o), &c));
  struct Guard {
    datamunge_algorithms_JohnsonTrace* p;
    ~Guard() { datamunge_algorithms_JohnsonTrace_free(p); }
  } guard{&c};
  JohnsonTrace t;
  t.analysis     = convert(c.analysis);
  t.vertex_count = c.vertex_count;
  t.edges        = edges;
  t.events.reserve(c.event_count);
  for (std::size_t i = 0; i < c.event_count; ++i) {
    const auto& e = c.events[i];
    t.events.push_back({static_cast<JohnsonAction>(e.action), e.pass, e.source, e.edge, e.u, e.v, e.before,
                        e.candidate, e.after, e.stale});
  }
  return t;
}
} // namespace datamunge::algorithms
