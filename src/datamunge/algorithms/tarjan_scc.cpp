/// @file tarjan_scc.cpp
/// @brief C++ wrapper over the C explicit-stack Tarjan traversal (tarjan_scc.h).
#include <datamunge/algorithms/tarjan_scc.h>
#include <datamunge/algorithms/tarjan_scc.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
/// @brief Run the C kernel on row views and convert its owned result.
TarjanSCCRun
execute(int n, const std::vector<std::vector<int>>& adj, const TarjanSCCOptions& o, bool capture) {
  std::vector<const int*>  rows(adj.size());
  std::vector<std::size_t> sizes(adj.size());
  for (std::size_t i = 0; i < adj.size(); ++i) {
    rows[i]  = adj[i].data();
    sizes[i] = adj[i].size();
  }
  const datamunge_algorithms_TarjanSCCAdjacency view{rows.data(), sizes.data(), adj.size()};
  const datamunge_algorithms_TarjanSCCOptions   co{o.max_vertices, o.max_edges, o.max_records};
  datamunge_algorithms_TarjanSCCRun             c{};
  base::check(capture ? datamunge_algorithms_tarjan_scc_trace(n, view, &co, &c)
                      : datamunge_algorithms_tarjan_scc_run(n, view, &co, &c));
  struct Guard {
    datamunge_algorithms_TarjanSCCRun* p;
    ~Guard() { datamunge_algorithms_TarjanSCCRun_free(p); }
  } guard{&c};
  TarjanSCCRun r;
  r.components.assign(c.components, c.components + c.vertex_count);
  r.discovery.assign(c.discovery, c.discovery + c.vertex_count);
  r.low.assign(c.low, c.low + c.vertex_count);
  r.component_count     = c.component_count;
  r.discoveries         = c.discoveries;
  r.edge_visits         = c.edge_visits;
  r.active_edge_updates = c.active_edge_updates;
  r.child_propagations  = c.child_propagations;
  r.peak_frames         = c.peak_frames;
  r.steps.reserve(c.step_count);
  for (std::size_t k = 0; k < c.step_count; ++k) {
    const auto& s = c.steps[k];
    r.steps.push_back({s.action, s.vertex, s.other, s.discovery, s.low, s.component, s.active});
  }
  return r;
}
} // namespace
TarjanSCCRun
tarjan_scc_run(int n, const std::vector<std::vector<int>>& adj, const TarjanSCCOptions& options) {
  return execute(n, adj, options, false);
}
TarjanSCCRun
tarjan_scc_trace(int n, const std::vector<std::vector<int>>& adj, const TarjanSCCOptions& options) {
  return execute(n, adj, options, true);
}
std::vector<int> tarjan_scc(int n, const std::vector<std::vector<int>>& adj) {
  return tarjan_scc_run(n, adj).components;
}
} // namespace datamunge::algorithms
