/// @file topological_sort.cpp
/// @brief C++ wrapper over the C Kahn sort (topological_sort.h).
#include <datamunge/algorithms/topological_sort.h>
#include <datamunge/algorithms/topological_sort.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
/// @brief Copy edges into the C layout.
std::vector<datamunge_algorithms_TopologicalEdge>
c_edges(const std::vector<std::pair<std::size_t, std::size_t>>& edges) {
  std::vector<datamunge_algorithms_TopologicalEdge> out(edges.size());
  for (std::size_t i = 0; i < edges.size(); ++i) out[i] = {edges[i].first, edges[i].second};
  return out;
}
/// @brief Run the C kernel and convert its owned result.
TopologicalRun execute(
    std::size_t                                             n,
    const std::vector<std::pair<std::size_t, std::size_t>>& edges,
    const TopologicalOptions&                               o,
    bool                                                    capture) {
  const auto                                    ce = c_edges(edges);
  const datamunge_algorithms_TopologicalOptions co{o.max_vertices, o.max_edges, o.max_records};
  datamunge_algorithms_TopologicalRun           c{};
  base::check(capture ? datamunge_algorithms_topological_sort_trace(n, ce.data(), ce.size(), &co, &c)
                      : datamunge_algorithms_topological_sort_run(n, ce.data(), ce.size(), &co, &c));
  struct Guard {
    datamunge_algorithms_TopologicalRun* p;
    ~Guard() { datamunge_algorithms_TopologicalRun_free(p); }
  } guard{&c};
  TopologicalRun r;
  r.result.is_dag = c.is_dag;
  r.emitted.assign(c.emitted, c.emitted + c.emitted_count);
  if (c.is_dag)
    r.result.order = r.emitted;
  r.positions.assign(c.positions, c.positions + c.n);
  r.levels.assign(c.levels, c.levels + c.n);
  r.initial_indegree.assign(c.initial_indegree, c.initial_indegree + c.n);
  r.remaining_indegree.assign(c.remaining_indegree, c.remaining_indegree + c.n);
  r.edge_visits = c.edge_visits;
  r.enqueues    = c.enqueues;
  r.steps.reserve(c.step_count);
  for (std::size_t k = 0; k < c.step_count; ++k) {
    const auto& s = c.steps[k];
    r.steps.push_back({s.action, s.vertex, s.other, s.degree_before, s.degree_after, s.ready, s.emitted});
  }
  return r;
}
} // namespace
TopologicalRun topological_sort_run(
    std::size_t                                             n,
    const std::vector<std::pair<std::size_t, std::size_t>>& edges,
    const TopologicalOptions&                               options) {
  return execute(n, edges, options, false);
}
TopologicalRun topological_sort_trace(
    std::size_t                                             n,
    const std::vector<std::pair<std::size_t, std::size_t>>& edges,
    const TopologicalOptions&                               options) {
  return execute(n, edges, options, true);
}
TopologicalSortResult topological_sort(
    std::size_t                                             n,
    const std::vector<std::pair<std::size_t, std::size_t>>& edges) {
  return topological_sort_run(n, edges).result;
}
bool is_topological_order(
    std::size_t                                             n,
    const std::vector<std::pair<std::size_t, std::size_t>>& edges,
    const std::vector<std::size_t>&                         order) {
  const auto ce  = c_edges(edges);
  bool       ok  = false;
  base::check(datamunge_algorithms_is_topological_order(n, ce.data(), ce.size(), order.data(), order.size(), &ok));
  return ok;
}
} // namespace datamunge::algorithms
