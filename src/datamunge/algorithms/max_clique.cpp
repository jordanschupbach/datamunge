/// @file max_clique.cpp
/// @brief C++ wrapper over the C maximum clique search (datamunge/algorithms/max_clique.h).

#include <datamunge/algorithms/max_clique.h>
#include <datamunge/algorithms/max_clique.hpp>
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {
namespace {
/// @brief Compressed copy of adjacency lists.
struct Csr {
  std::vector<std::size_t> offsets{0}; ///< rows + 1 offsets.
  std::vector<int>         neighbours; ///< Concatenated lists.
};
/// @brief Compresses @p adj.
Csr compress(const std::vector<std::vector<int>>& adj) {
  Csr c;
  c.offsets.reserve(adj.size() + 1);
  for (const auto& row : adj) {
    c.neighbours.insert(c.neighbours.end(), row.begin(), row.end());
    c.offsets.push_back(c.neighbours.size());
  }
  return c;
}
/// @brief Expands a C graph.
std::vector<std::vector<int>> expand(const datamunge_algorithms_MaxCliqueGraph& g) {
  std::vector<std::vector<int>> out(g.rows);
  for (std::size_t u = 0; u < g.rows; ++u)
    out[u].assign(g.neighbours + g.offsets[u], g.neighbours + g.offsets[u + 1]);
  return out;
}
/// @brief Copies an int array.
std::vector<int> ints(const int* p, std::size_t n) {
  return n ? std::vector<int>(p, p + n) : std::vector<int>();
}
/// @brief Copies a C analysis.
MaxCliqueAnalysis from_c(const datamunge_algorithms_MaxCliqueAnalysis& a) {
  MaxCliqueAnalysis out;
  out.clique      = ints(a.clique, a.clique_size);
  out.complete    = a.complete;
  out.upper_bound = a.upper_bound;
  out.edges       = a.edges;
  const auto& w   = a.work;
  out.work = {w.nodes, w.colour_checks, w.candidate_checks, w.branches, w.prunes, w.improvements, w.max_depth};
  return out;
}
/// @brief Owns a C graph.
struct GraphOwner {
  datamunge_algorithms_MaxCliqueGraph g{}; ///< Owned graph.
  ~GraphOwner() { datamunge_algorithms_MaxCliqueGraph_free(&g); }
};
} // namespace
std::vector<int> max_clique_dyn(int n, const std::vector<std::vector<int>>& adj) {
  return max_clique_analyze(n, adj).clique;
}
MaxCliqueAnalysis
max_clique_analyze(int n, const std::vector<std::vector<int>>& adj, std::size_t max_nodes) {
  const auto c = compress(adj);
  struct Owner {
    datamunge_algorithms_MaxCliqueAnalysis a{};
    ~Owner() { datamunge_algorithms_MaxCliqueAnalysis_free(&a); }
  } o;
  base::check(datamunge_algorithms_max_clique_analyze(
      n, adj.size(), c.offsets.data(), c.neighbours.data(), max_nodes, &o.a));
  return from_c(o.a);
}
MaxCliqueTrace max_clique_trace(
    int                                  n,
    const std::vector<std::vector<int>>& adj,
    std::size_t                          max_nodes,
    std::size_t                          limit) {
  const auto c = compress(adj);
  struct Owner {
    datamunge_algorithms_MaxCliqueTrace t{};
    ~Owner() { datamunge_algorithms_MaxCliqueTrace_free(&t); }
  } o;
  base::check(datamunge_algorithms_max_clique_trace(
      n, adj.size(), c.offsets.data(), c.neighbours.data(), max_nodes, limit, &o.t));
  MaxCliqueTrace out;
  out.n        = o.t.n;
  out.input    = expand(o.t.input);
  out.analysis = from_c(o.t.analysis);
  out.nodes.reserve(o.t.node_count);
  for (std::size_t k = 0; k < o.t.node_count; ++k) {
    const auto& x = o.t.nodes[k];
    out.nodes.push_back({x.id, ints(x.clique, x.clique_size), ints(x.candidates, x.candidate_count),
                         ints(x.order, x.order_size), ints(x.colours, x.order_size), x.best_before});
  }
  out.colour_checks.reserve(o.t.colour_check_count);
  for (std::size_t k = 0; k < o.t.colour_check_count; ++k) {
    const auto& x = o.t.colour_checks[k];
    out.colour_checks.push_back({x.node, x.vertex, x.against, x.colour, x.conflict});
  }
  out.decisions.reserve(o.t.decision_count);
  for (std::size_t k = 0; k < o.t.decision_count; ++k) {
    const auto& x = o.t.decisions[k];
    out.decisions.push_back({x.kind, x.node, x.vertex, x.active_size, x.bound, x.best_before, x.best_after});
  }
  out.captured_entries = o.t.captured_entries;
  return out;
}
std::vector<std::vector<int>> max_clique_normalize(
    int                                  n,
    const std::vector<std::vector<int>>& adj) {
  const auto c = compress(adj);
  GraphOwner o;
  base::check(datamunge_algorithms_max_clique_normalize(n, adj.size(), c.offsets.data(), c.neighbours.data(), &o.g));
  return expand(o.g);
}
std::vector<std::vector<int>> max_clique_demo_graph() {
  GraphOwner o;
  base::check(datamunge_algorithms_max_clique_demo_graph(&o.g));
  return expand(o.g);
}
std::vector<MaxCliqueDensityRow> max_clique_density_study() {
  struct Owner {
    datamunge_algorithms_MaxCliqueDensityStudy s{};
    ~Owner() { datamunge_algorithms_MaxCliqueDensityStudy_free(&s); }
  } o;
  base::check(datamunge_algorithms_max_clique_density_study(&o.s));
  std::vector<MaxCliqueDensityRow> out;
  out.reserve(o.s.row_count);
  for (std::size_t k = 0; k < o.s.row_count; ++k) {
    const auto&         r = o.s.rows[k];
    MaxCliqueDensityRow row;
    row.percent  = r.percent;
    row.graph    = expand(r.graph);
    row.analysis = from_c(r.analysis);
    out.push_back(std::move(row));
  }
  return out;
}
} // namespace datamunge::algorithms
