/// @file subgraph_isomorphism.cpp
/// @brief C++ wrapper over the C degree/assigned-edge backtracker (subgraph_isomorphism.h).
#include <datamunge/algorithms/subgraph_isomorphism.h>
#include <datamunge/algorithms/subgraph_isomorphism.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
/// @brief Borrowed list pointers and lengths.
struct Lists {
  std::vector<const int*>  rows;
  std::vector<std::size_t> sizes;
  explicit Lists(const std::vector<std::vector<int>>& x) {
    rows.reserve(x.size());
    sizes.reserve(x.size());
    for (const auto& row : x) {
      rows.push_back(row.data());
      sizes.push_back(row.size());
    }
  }
  datamunge_algorithms_SubgraphAdjacency view() const { return {rows.data(), sizes.data(), rows.size()}; }
};
/// @brief Rows of a flat zero/one matrix.
std::vector<std::vector<char>> rows_of(const char* m, std::size_t n) {
  std::vector<std::vector<char>> out;
  out.reserve(n);
  for (std::size_t i = 0; i < n; ++i) out.emplace_back(m + i * n, m + (i + 1) * n);
  return out;
}
/// @brief Run the C search and convert its owned result.
SubgraphRun run(
    int                                  np,
    const std::vector<std::vector<int>>& p,
    int                                  ng,
    const std::vector<std::vector<int>>& g,
    const SubgraphOptions&               o,
    bool                                 capture) {
  const Lists                                lp(p), lg(g);
  const datamunge_algorithms_SubgraphOptions co{
      o.max_matrix_cells, o.max_pattern_vertices, o.max_candidate_trials, o.max_history_values};
  datamunge_algorithms_SubgraphRun c{};
  base::check(capture ? datamunge_algorithms_subgraph_isomorphism_trace(np, lp.view(), ng, lg.view(), &co, &c)
                      : datamunge_algorithms_subgraph_isomorphism_run(np, lp.view(), ng, lg.view(), &co, &c));
  struct Guard {
    datamunge_algorithms_SubgraphRun* p;
    ~Guard() { datamunge_algorithms_SubgraphRun_free(p); }
  } guard{&c};
  SubgraphRun r;
  r.match.found = c.found;
  r.match.mapping.assign(c.mapping, c.mapping + c.mapping_size);
  r.target_matched.assign(c.target_matched, c.target_matched + c.target_count);
  r.pattern_degrees.assign(c.pattern_degrees, c.pattern_degrees + c.pattern_degree_count);
  r.target_degrees.assign(c.target_degrees, c.target_degrees + c.target_degree_count);
  r.candidate_trials     = c.candidate_trials;
  r.used_prunes          = c.used_prunes;
  r.degree_prunes        = c.degree_prunes;
  r.assigned_pair_visits = c.assigned_pair_visits;
  r.required_edge_tests  = c.required_edge_tests;
  r.adjacency_prunes     = c.adjacency_prunes;
  r.assignments          = c.assignments;
  r.backtracks           = c.backtracks;
  if (c.pattern_matrix) r.pattern_matrix = rows_of(c.pattern_matrix, c.pattern_order);
  if (c.target_matrix) r.target_matrix = rows_of(c.target_matrix, c.target_order);
  const auto a = static_cast<std::size_t>(np);
  r.steps.reserve(c.step_count);
  for (std::size_t k = 0; k < c.step_count; ++k) {
    const auto& s = c.steps[k];
    r.steps.push_back({s.depth, s.target, s.action, std::vector<int>(s.mapping, s.mapping + a)});
  }
  return r;
}
} // namespace
SubgraphRun subgraph_isomorphism_run(
    int                                  np,
    const std::vector<std::vector<int>>& p,
    int                                  ng,
    const std::vector<std::vector<int>>& g,
    const SubgraphOptions&               o) {
  return run(np, p, ng, g, o, false);
}
SubgraphRun subgraph_isomorphism_trace(
    int                                  np,
    const std::vector<std::vector<int>>& p,
    int                                  ng,
    const std::vector<std::vector<int>>& g,
    const SubgraphOptions&               o) {
  return run(np, p, ng, g, o, true);
}
SubgraphMatch subgraph_isomorphism(
    int                                  np,
    const std::vector<std::vector<int>>& p,
    int                                  ng,
    const std::vector<std::vector<int>>& g) {
  return subgraph_isomorphism_run(np, p, ng, g).match;
}
std::vector<std::vector<int>> subgraph_cycle_graph(std::size_t n) {
  int* data = nullptr;
  base::check(datamunge_algorithms_subgraph_cycle_graph(n, &data));
  base::CBuffer<int>            owned(data);
  std::vector<std::vector<int>> g(n);
  for (std::size_t i = 0; i < n; ++i) g[i] = {data[2 * i], data[2 * i + 1]};
  return g;
}
} // namespace datamunge::algorithms
