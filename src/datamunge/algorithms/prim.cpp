/// @file prim.cpp
/// @brief C++ wrapper over the C lazy-heap Prim producer (prim.h).
#include <datamunge/algorithms/prim.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
/// @brief Copies C++ edge tuples into C edges.
std::vector<datamunge_algorithms_WeightedEdge> to_c(const std::vector<WeightedEdge>& edges) {
  std::vector<datamunge_algorithms_WeightedEdge> ce;
  ce.reserve(edges.size());
  for (const auto& [u, v, w] : edges) ce.push_back({u, v, w});
  return ce;
}
/// @brief Converts a C run (not released here).
PrimRun convert(const datamunge_algorithms_PrimRun& c) {
  PrimRun r;
  r.tree.edges.reserve(c.tree.edge_count);
  for (std::size_t i = 0; i < c.tree.edge_count; ++i)
    r.tree.edges.emplace_back(c.tree.edges[i].u, c.tree.edges[i].v, c.tree.edges[i].weight);
  r.tree.total_weight      = c.tree.total_weight;
  r.tree.is_connected      = c.tree.is_connected;
  r.reached                = c.reached;
  r.pushes                 = c.pushes;
  r.pops                   = c.pops;
  r.stale                  = c.stale;
  r.adjacency_entries      = c.adjacency_entries;
  r.operations             = c.operations;
  return r;
}
} // namespace
MinimumSpanningTree prim(std::size_t n, const std::vector<WeightedEdge>& edges, std::size_t start) {
  return prim_run(n, edges, start, {}).tree;
}
PrimRun prim_run(std::size_t n, const std::vector<WeightedEdge>& edges, std::size_t start, PrimOptions options) {
  const auto ce = to_c(edges);
  datamunge_algorithms_PrimRun c{};
  base::check(datamunge_algorithms_prim_run(n, ce.data(), ce.size(), start,
                                            {options.max_operations, options.max_trace_records}, &c));
  struct Guard {
    datamunge_algorithms_PrimRun* p;
    ~Guard() { datamunge_algorithms_PrimRun_free(p); }
  } guard{&c};
  return convert(c);
}
PrimTrace prim_trace(std::size_t n, const std::vector<WeightedEdge>& edges, std::size_t start, PrimOptions options) {
  const auto ce = to_c(edges);
  datamunge_algorithms_PrimTrace c{};
  base::check(datamunge_algorithms_prim_trace(n, ce.data(), ce.size(), start,
                                              {options.max_operations, options.max_trace_records}, &c));
  struct Guard {
    datamunge_algorithms_PrimTrace* p;
    ~Guard() { datamunge_algorithms_PrimTrace_free(p); }
  } guard{&c};
  PrimTrace t;
  t.run   = convert(c.run);
  t.start = c.start;
  t.events.reserve(c.event_count);
  for (std::size_t i = 0; i < c.event_count; ++i) {
    const auto& e = c.events[i];
    t.events.push_back({e.push, e.from, e.to, e.weight, e.frontier_after, e.accepted, e.reached_after});
  }
  return t;
}
} // namespace datamunge::algorithms
