/// @file boruvka.cpp
/// @brief C++ wrapper over the C Boruvka kernel (boruvka.h).
#include <datamunge/algorithms/boruvka.hpp>
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {
namespace {
static_assert(sizeof(WeightedEdge) == sizeof(datamunge_algorithms_WeightedEdge),
              "edge layout must match the C record (dyadic reserve limit uses its size)");
/// @brief Runs the C kernel and converts its owned result.
BoruvkaTrace run(std::size_t n, const std::vector<WeightedEdge>& edges, bool record) {
  std::vector<datamunge_algorithms_WeightedEdge> ce;
  ce.reserve(edges.size());
  for (const auto& [u, v, w] : edges) ce.push_back({u, v, w});
  datamunge_algorithms_BoruvkaTrace c{};
  base::check(datamunge_algorithms_boruvka_trace(n, ce.data(), ce.size(), record ? 1 : 0, &c));
  struct Guard {
    datamunge_algorithms_BoruvkaTrace* p;
    ~Guard() { datamunge_algorithms_BoruvkaTrace_free(p); }
  } guard{&c};
  BoruvkaTrace out;
  out.forest.edges.reserve(c.forest.edge_count);
  for (std::size_t i = 0; i < c.forest.edge_count; ++i)
    out.forest.edges.emplace_back(c.forest.edges[i].u, c.forest.edges[i].v, c.forest.edges[i].weight);
  out.forest.total_weight = c.forest.total_weight;
  out.forest.is_connected = c.forest.is_connected;
  out.vertex_count = c.vertex_count;
  out.component_count = c.component_count;
  out.edge_scans = c.edge_scans;
  out.phases.reserve(c.phase_count);
  for (std::size_t k = 0; k < c.phase_count; ++k) {
    const auto& p = c.phases[k];
    BoruvkaPhase phase;
    phase.component_labels.assign(p.component_labels, p.component_labels + c.vertex_count);
    phase.choices.reserve(p.choice_count);
    for (std::size_t i = 0; i < p.choice_count; ++i)
      phase.choices.push_back({p.choices[i].component_label, p.choices[i].edge_index});
    if (p.accepted_count)
      phase.accepted_edge_indices.assign(p.accepted_edge_indices, p.accepted_edge_indices + p.accepted_count);
    phase.components_before = p.components_before;
    phase.components_after = p.components_after;
    phase.edges_scanned = p.edges_scanned;
    out.phases.push_back(std::move(phase));
  }
  return out;
}
} // namespace
MinimumSpanningTree boruvka(std::size_t n,const std::vector<WeightedEdge>& edges) {
  return run(n, edges, false).forest;
}
BoruvkaTrace boruvka_trace(std::size_t n,const std::vector<WeightedEdge>& edges) {
  return run(n, edges, true);
}
std::vector<WeightedEdge> dyadic_path_edges(std::size_t n) {
  datamunge_algorithms_WeightedEdge* c = nullptr;
  base::check(datamunge_algorithms_dyadic_path_edges(n, &c));
  base::CBuffer<datamunge_algorithms_WeightedEdge> hold(c);
  std::vector<WeightedEdge> edges;
  if (n > 0) edges.reserve(n - 1);
  for (std::size_t i = 1; i < n; ++i) edges.emplace_back(c[i - 1].u, c[i - 1].v, c[i - 1].weight);
  return edges;
}
} // namespace datamunge::algorithms
