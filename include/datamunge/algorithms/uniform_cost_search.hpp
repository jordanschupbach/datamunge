#include <tuple>
#pragma once
/// @file uniform_cost_search.hpp
/// @brief Checked native uniform cost search and actual producing diagnostics.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <datamunge/algorithms/uniform_cost_search.h>
#include <datamunge/base/bridge.hpp>
#include <functional>
#include <limits>
#include <queue>
#include <stdexcept>
#include <utility>
#include <vector>
namespace datamunge::algorithms {
/// @brief Actual goal-directed Dijkstra result.
/// @par Example
/// @code
/// auto r=dm::algorithms::uniform_cost_search(2,{{{1,2}},{}},0,1);
/// @endcode
/// @par References
/// - The accompanying report derives the implemented recurrence.
/// @see Other operations in this header.
struct UniformCostResult {
  double              cost{0};       ///< Goal distance when found;0 otherwise, consult found.
  std::vector<int>    path;          ///< Actual predecessor path when found; empty otherwise.
  bool                found{false};  ///< Goal was settled.
  int                 expanded{0};   ///< Actual first-time vertex settlements, including goal.
  std::vector<int>    settled;       ///< Actual settlement order.
  std::vector<double> settled_costs; ///< Actual distances aligned to settled.
  std::size_t edge_checks{0}; ///< Actual outgoing relaxation checks; goal edges not processed.
  std::size_t relaxations{0}; ///< Actual successful distance decreases.
};
/// @brief Find a least-cost path using a minimum-distance frontier.
/// All edges validated before early stopping. Equal queue distances settle smaller vertex ID first; strict improvements retain earlier parent ties. O((n+m)log(n+m)) time, O(n+m) storage; no shared state.
/// @param n Positive vertex count<=1000000, exactly adj.size().
/// @param adj Complete directed adjacency; finite nonnegative weights and in-range endpoints, <=10000000 edges.
/// @param start In-range source.
/// @param goal In-range goal.
/// @return Actual path, cost, settlements and work; unreachable has found=false.
/// @throws std::invalid_argument Invalid dimensions, endpoint or weight.
/// @throws std::length_error Vertex/edge budget exceeded.
/// @throws std::overflow_error A considered path sum is nonfinite.
/// @par Example
/// @code
/// auto r=dm::algorithms::uniform_cost_search(2,{{{1,2}},{}},0,1); //cost2
/// @endcode
/// @par References
/// - The accompanying report derives the implemented recurrence.
/// @see Other operations in this header.
inline UniformCostResult uniform_cost_search(
    int                                                     n,
    const std::vector<std::vector<std::pair<int, double>>>& adj,
    int                                                     start,
    int                                                     goal) {
  std::vector<std::size_t>                          offsets(adj.size() + 1, 0);
  std::vector<datamunge_algorithms_UniformCostEdge> edges;
  for (std::size_t u = 0; u < adj.size(); ++u) {
    for (auto [v, w] : adj[u])
      edges.push_back({v, w});
    offsets[u + 1] = edges.size();
  }
  datamunge_algorithms_UniformCostResult c{};
  base::check(datamunge_algorithms_uniform_cost_search(
      n, adj.size(), offsets.data(), edges.data(), start, goal, &c));
  struct Free {
    datamunge_algorithms_UniformCostResult* p;
    ~Free() { datamunge_algorithms_UniformCostResult_free(p); }
  } guard{&c};
  UniformCostResult r;
  r.cost  = c.cost;
  r.found = c.found != 0;
  r.path.assign(c.path, c.path + c.path_size);
  r.expanded = c.expanded;
  r.settled.assign(c.settled, c.settled + c.settled_size);
  r.settled_costs.assign(c.settled_costs, c.settled_costs + c.settled_size);
  r.edge_checks = c.edge_checks;
  r.relaxations = c.relaxations;
  return r;
}
/// @brief Return the original undirected ten-node UCS experiment.
/// Vertices6..9 lie beyond goal5; no labels or answers are baked into search.
/// @return Owned adjacency with the original12 undirected edges.
/// @par Example
/// @code
/// auto graph=dm::algorithms::uniform_cost_example_graph();
/// @endcode
/// @par References
/// - The accompanying report derives the implemented recurrence.
/// @see Other operations in this header.
inline std::vector<std::vector<std::pair<int, double>>> uniform_cost_example_graph() {
  std::vector<std::vector<std::pair<int, double>>> adj(10);
  std::size_t                                      count = 0;
  const auto* edges = datamunge_algorithms_uniform_cost_example_edges(&count);
  for (std::size_t i = 0; i < count; ++i) {
    adj[edges[i].u].push_back({edges[i].v, edges[i].weight});
    adj[edges[i].v].push_back({edges[i].u, edges[i].weight});
  }
  return adj;
}

} // namespace datamunge::algorithms
