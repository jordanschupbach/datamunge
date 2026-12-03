/// @file tarjan_lca.cpp
/// @brief C++ wrapper over the C offline LCA (tarjan_lca.h).
#include <datamunge/algorithms/tarjan_lca.h>
#include <datamunge/algorithms/tarjan_lca.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
/// @brief Copy vertex pairs into the C layout.
std::vector<datamunge_algorithms_TarjanLCAPair>
pairs(const std::vector<std::pair<std::size_t, std::size_t>>& v) {
  std::vector<datamunge_algorithms_TarjanLCAPair> out(v.size());
  for (std::size_t i = 0; i < v.size(); ++i) out[i] = {v[i].first, v[i].second};
  return out;
}
/// @brief Run the C kernel and convert its owned result.
TarjanLCARun execute(
    std::size_t                                             n,
    std::size_t                                             root,
    const std::vector<std::pair<std::size_t, std::size_t>>& edges,
    const std::vector<std::pair<std::size_t, std::size_t>>& queries,
    const TarjanLCAOptions&                                 o,
    bool                                                    capture) {
  const auto                                  ce = pairs(edges), cq = pairs(queries);
  const datamunge_algorithms_TarjanLCAOptions co{o.max_vertices, o.max_queries, o.max_records};
  datamunge_algorithms_TarjanLCARun           c{};
  base::check(capture ? datamunge_algorithms_tarjan_lca_trace(n, root, ce.data(), ce.size(), cq.data(), cq.size(), &co, &c)
                      : datamunge_algorithms_tarjan_lca_run(n, root, ce.data(), ce.size(), cq.data(), cq.size(), &co, &c));
  struct Guard {
    datamunge_algorithms_TarjanLCARun* p;
    ~Guard() { datamunge_algorithms_TarjanLCARun_free(p); }
  } guard{&c};
  TarjanLCARun r;
  r.lca.assign(c.lca, c.lca + c.lca_count);
  r.entered.assign(c.entered, c.entered + c.node_count);
  r.finished.assign(c.finished, c.finished + c.node_count);
  r.preflight_nodes = c.preflight_nodes;
  r.preflight_edges = c.preflight_edges;
  r.edge_visits     = c.edge_visits;
  r.query_visits    = c.query_visits;
  r.answer_writes   = c.answer_writes;
  r.unions          = c.unions;
  r.find_calls      = c.find_calls;
  r.parent_hops     = c.parent_hops;
  r.steps.reserve(c.step_count);
  for (std::size_t k = 0; k < c.step_count; ++k) {
    const auto& s = c.steps[k];
    r.steps.push_back({s.action, s.vertex, s.other, s.query, s.representative, s.ancestor});
  }
  return r;
}
} // namespace
TarjanLCARun tarjan_lca_run(
    std::size_t                                             n,
    std::size_t                                             root,
    const std::vector<std::pair<std::size_t, std::size_t>>& edges,
    const std::vector<std::pair<std::size_t, std::size_t>>& queries,
    const TarjanLCAOptions&                                 options) {
  return execute(n, root, edges, queries, options, false);
}
TarjanLCARun tarjan_lca_trace(
    std::size_t                                             n,
    std::size_t                                             root,
    const std::vector<std::pair<std::size_t, std::size_t>>& edges,
    const std::vector<std::pair<std::size_t, std::size_t>>& queries,
    const TarjanLCAOptions&                                 options) {
  return execute(n, root, edges, queries, options, true);
}
std::vector<std::size_t> tarjan_offline_lca(
    std::size_t                                             n,
    std::size_t                                             root,
    const std::vector<std::pair<std::size_t, std::size_t>>& edges,
    const std::vector<std::pair<std::size_t, std::size_t>>& queries) {
  return tarjan_lca_run(n, root, edges, queries).lca;
}
} // namespace datamunge::algorithms
