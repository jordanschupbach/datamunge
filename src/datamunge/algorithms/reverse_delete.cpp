/// @file reverse_delete.cpp
/// @brief Reverse-delete forests (wrapper over datamunge/algorithms/reverse_delete.h).
#include <datamunge/algorithms/reverse_delete.hpp>

#include <datamunge/algorithms/reverse_delete.h>
#include <datamunge/base/bridge.hpp>

/// @brief Canonical undirected forest implementation.
namespace datamunge::algorithms {
namespace {
/// @brief Run the C producer and convert its owned result.
/// @param n Vertex count.
/// @param edges Borrowed complete graph.
/// @param o Policies.
/// @param capture Retain masks.
/// @return Owned result.
ReverseDeleteRun solve(std::size_t n, const std::vector<WeightedEdge>& edges, const ReverseDeleteOptions& o,
                       bool capture) {
  std::vector<datamunge_algorithms_WeightedEdge> ce;
  ce.reserve(edges.size());
  for (const auto& [u, v, w] : edges) ce.push_back({u, v, w});
  const datamunge_algorithms_ReverseDeleteOptions co{o.max_vertices, o.max_edges, o.max_edge_visits,
                                                     o.max_trace_entries};
  datamunge_algorithms_ReverseDeleteRun c{};
  base::check(datamunge_algorithms_reverse_delete_run(n, ce.data(), ce.size(), &co, capture ? 1 : 0, &c));
  struct Guard {
    datamunge_algorithms_ReverseDeleteRun* p;
    ~Guard() { datamunge_algorithms_ReverseDeleteRun_free(p); }
  } guard{&c};
  ReverseDeleteRun out;
  out.forest.edges.reserve(c.forest.edge_count);
  for (std::size_t i = 0; i < c.forest.edge_count; ++i)
    out.forest.edges.emplace_back(c.forest.edges[i].u, c.forest.edges[i].v, c.forest.edges[i].weight);
  out.forest.total_weight = c.forest.total_weight;
  out.forest.is_connected = c.forest.is_connected;
  out.order.assign(c.order, c.order + c.edge_count);
  out.kept.assign(c.kept, c.kept + c.edge_count);
  out.initial_components  = c.initial_components;
  out.connectivity_passes = c.connectivity_passes;
  out.edge_visits         = c.edge_visits;
  out.union_attempts      = c.union_attempts;
  out.steps.reserve(c.step_count);
  for (std::size_t i = 0; i < c.step_count; ++i) {
    const auto& s = c.steps[i];
    out.steps.push_back({s.edge_index, s.components_without, s.removed,
                         std::vector<char>(s.kept, s.kept + c.edge_count)});
  }
  return out;
}
} // namespace
ReverseDeleteRun reverse_delete_run(
    std::size_t                      n,
    const std::vector<WeightedEdge>& e,
    const ReverseDeleteOptions&      o) {
  return solve(n, e, o, false);
}
ReverseDeleteRun reverse_delete_trace(
    std::size_t                      n,
    const std::vector<WeightedEdge>& e,
    const ReverseDeleteOptions&      o) {
  return solve(n, e, o, true);
}
MinimumSpanningTree reverse_delete(std::size_t n, const std::vector<WeightedEdge>& e) {
  return solve(n, e, {}, false).forest;
}
std::vector<WeightedEdge> reverse_delete_cycle(std::size_t n) {
  datamunge_algorithms_WeightedEdge* c = nullptr;
  base::check(datamunge_algorithms_reverse_delete_cycle(n, &c));
  base::CBuffer<datamunge_algorithms_WeightedEdge> owned(c);
  std::vector<WeightedEdge> edges;
  edges.reserve(n);
  for (std::size_t i = 0; i < n; ++i) edges.emplace_back(c[i].u, c[i].v, c[i].weight);
  return edges;
}
} // namespace datamunge::algorithms
