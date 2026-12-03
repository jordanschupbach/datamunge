/// @file graph_coloring.cpp
/// @brief C++ API over the C implementation (datamunge/algorithms/graph_coloring.h).
#include <datamunge/algorithms/graph_coloring.h>
#include <datamunge/algorithms/graph_coloring.hpp>
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {
namespace {
std::vector<std::size_t> flat(const std::vector<std::pair<std::size_t, std::size_t>>& edges) {
  std::vector<std::size_t> out;
  out.reserve(2 * edges.size());
  for (const auto& [u, v] : edges) out.push_back(u), out.push_back(v);
  return out;
}
datamunge_algorithms_ColoringOptions c_options(const ColoringOptions& o) {
  return {o.max_vertices, o.max_edges, o.max_events};
}
ColoringAnalysis take(const datamunge_algorithms_ColoringAnalysis& c) {
  ColoringAnalysis a;
  a.result.color.assign(c.color, c.color + c.n);
  a.result.num_colors = c.num_colors;
  a.degree.assign(c.degree, c.degree + c.n);
  a.order.assign(c.order, c.order + c.n);
  const auto& w            = c.work;
  a.work.vertices          = w.vertices;
  a.work.edge_records      = w.edge_records;
  a.work.ignored_loops     = w.ignored_loops;
  a.work.adjacency_entries = w.adjacency_entries;
  a.work.sort_comparisons  = w.sort_comparisons;
  a.work.marker_slots      = w.marker_slots;
  a.work.neighbor_visits   = w.neighbor_visits;
  a.work.marker_writes     = w.marker_writes;
  a.work.color_probes      = w.color_probes;
  a.work.assignments       = w.assignments;
  a.work.max_degree        = w.max_degree;
  return a;
}
} // namespace
ColoringResult greedy_coloring(
    std::size_t                                             n,
    const std::vector<std::pair<std::size_t, std::size_t>>& edges) {
  return greedy_coloring_analyze(n, edges, {0, 0, 0}).result;
}
ColoringAnalysis greedy_coloring_analyze(
    std::size_t                                             n,
    const std::vector<std::pair<std::size_t, std::size_t>>& edges,
    ColoringOptions                                         options) {
  const auto e = flat(edges);
  datamunge_algorithms_ColoringAnalysis c{};
  base::check(datamunge_algorithms_greedy_coloring_analyze(n, e.data(), edges.size(), c_options(options), &c));
  base::Handle<datamunge_algorithms_ColoringAnalysis, datamunge_algorithms_ColoringAnalysis_free> owned(&c);
  return take(c);
}
ColoringTrace greedy_coloring_trace(
    std::size_t                                             n,
    const std::vector<std::pair<std::size_t, std::size_t>>& edges,
    ColoringOptions                                         options) {
  const auto e = flat(edges);
  datamunge_algorithms_ColoringTrace c{};
  base::check(datamunge_algorithms_greedy_coloring_trace(n, e.data(), edges.size(), c_options(options), &c));
  base::Handle<datamunge_algorithms_ColoringTrace, datamunge_algorithms_ColoringTrace_free> owned(&c);
  ColoringTrace t;
  t.analysis = take(c.analysis);
  t.events.reserve(c.event_count);
  for (std::size_t k = 0; k < c.event_count; ++k) {
    const auto& x = c.events[k];
    t.events.push_back({static_cast<ColoringAction>(x.action), x.vertex, x.neighbor, x.color, x.colored != 0,
                        x.flag != 0});
  }
  return t;
}
bool is_proper_coloring(
    std::size_t                                             n,
    const std::vector<std::pair<std::size_t, std::size_t>>& edges,
    const std::vector<std::size_t>&                         color) {
  const auto e = flat(edges);
  return datamunge_algorithms_is_proper_coloring(n, e.data(), edges.size(), color.data(), color.size()) != 0;
}
} // namespace datamunge::algorithms
