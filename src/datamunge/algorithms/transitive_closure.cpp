/// @file transitive_closure.cpp
/// @brief C++ wrapper over the C Warshall closure (transitive_closure.h).
#include <datamunge/algorithms/transitive_closure.h>
#include <datamunge/algorithms/transitive_closure.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
/// @brief Private conversion helpers.
namespace {
/// @brief Expand a row-major 0/1 matrix to nested bit vectors.
std::vector<std::vector<bool>> to_matrix(const unsigned char* m, std::size_t n) {
  std::vector<std::vector<bool>> out(n, std::vector<bool>(n));
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < n; ++j)
      out[i][j] = m[i * n + j] != 0;
  return out;
}
/// @brief Run the C kernel and convert its result.
ClosureRun execute(
    std::size_t                                             n,
    const std::vector<std::pair<std::size_t, std::size_t>>& edges,
    bool                                                    reflexive,
    const ClosureOptions&                                   o,
    bool                                                    capture) {
  std::vector<std::size_t> flat;
  flat.reserve(edges.size() * 2);
  for (auto [u, v] : edges) {
    flat.push_back(u);
    flat.push_back(v);
  }
  datamunge_algorithms_ClosureRun c{};
  base::check(datamunge_algorithms_transitive_closure_run(
      n, flat.data(), edges.size(), reflexive ? 1 : 0,
      {o.max_cells, o.max_updates, o.max_history_values}, capture ? 1 : 0, &c));
  struct Free {
    datamunge_algorithms_ClosureRun* p;
    ~Free() { datamunge_algorithms_ClosureRun_free(p); }
  } guard{&c};
  ClosureRun r;
  r.reachable         = to_matrix(c.reachable, n);
  r.seeded_edges      = c.seeded_edges;
  r.row_tests         = c.row_tests;
  r.candidate_updates = c.candidate_updates;
  r.new_paths         = c.new_paths;
  r.phases.reserve(c.phase_count);
  for (std::size_t i = 0; i < c.phase_count; ++i) {
    const auto& p = c.phases[i];
    r.phases.push_back({p.intermediate, p.candidate_updates, p.new_paths, to_matrix(p.after, n)});
  }
  return r;
}
} // namespace
ClosureRun transitive_closure_run(
    std::size_t                                             n,
    const std::vector<std::pair<std::size_t, std::size_t>>& edges,
    bool                                                    reflexive,
    const ClosureOptions&                                   options) {
  return execute(n, edges, reflexive, options, false);
}
ClosureRun transitive_closure_trace(
    std::size_t                                             n,
    const std::vector<std::pair<std::size_t, std::size_t>>& edges,
    bool                                                    reflexive,
    const ClosureOptions&                                   options) {
  return execute(n, edges, reflexive, options, true);
}
std::vector<std::vector<bool>> transitive_closure(
    std::size_t                                             n,
    const std::vector<std::pair<std::size_t, std::size_t>>& edges,
    bool                                                    reflexive) {
  return transitive_closure_run(n, edges, reflexive).reachable;
}
} // namespace datamunge::algorithms
