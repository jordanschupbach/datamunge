/// @file grasp.cpp
/// @brief C++ API over the C implementation (datamunge/algorithms/grasp.h).
#include <datamunge/algorithms/grasp.h>
#include <datamunge/algorithms/grasp_analysis.hpp>
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {
namespace {
/// @brief C copy of an adjacency list: one flat entry array plus row pointers and lengths.
struct Graph {
  std::vector<datamunge_algorithms_GraspNeighbor>       entries;
  std::vector<const datamunge_algorithms_GraspNeighbor*> rows;
  std::vector<std::size_t>                              sizes;
  explicit Graph(const GraspAdjacency& adj) {
    std::size_t total = 0;
    for (const auto& row : adj)
      total += row.size();
    entries.reserve(total);
    sizes.reserve(adj.size());
    for (const auto& row : adj) {
      for (const auto& [u, w] : row)
        entries.push_back({u, w});
      sizes.push_back(row.size());
    }
    rows.reserve(adj.size());
    std::size_t at = 0;
    for (std::size_t size : sizes) {
      rows.push_back(entries.data() + at);
      at += size;
    }
  }
};
datamunge_algorithms_GraspOptions c_options(const GraspOptions& o) {
  return {o.max_vertices, o.max_adjacency_entries, o.max_local_passes, o.max_trace_entries};
}
GraspRun take(const datamunge_algorithms_GraspRun& c) {
  GraspRun r;
  r.result.value = c.value;
  r.result.side.assign(c.side, c.side + c.n);
  const auto& w                 = c.work;
  r.work.candidate_scores       = w.candidate_scores;
  r.work.construction_neighbors = w.construction_neighbors;
  r.work.rcl_tests              = w.rcl_tests;
  r.work.rng_words              = w.rng_words;
  r.work.local_passes           = w.local_passes;
  r.work.flip_tests             = w.flip_tests;
  r.work.local_neighbors        = w.local_neighbors;
  r.work.accepted_flips         = w.accepted_flips;
  r.work.objective_calls        = w.objective_calls;
  r.work.objective_neighbors    = w.objective_neighbors;
  r.work.restarts               = w.restarts;
  return r;
}
} // namespace
GraspMaxCutResult
grasp_max_cut(int n, const GraspAdjacency& adj, int iterations, double alpha, std::uint64_t seed) {
  GraspOptions o;
  o.max_vertices          = 0;
  o.max_adjacency_entries = 0;
  o.max_trace_entries     = 0;
  return grasp_max_cut_run(n, adj, iterations, alpha, seed, o).result;
}
GraspRun grasp_max_cut_run(
    int                   n,
    const GraspAdjacency& adj,
    int                   iterations,
    double                alpha,
    std::uint64_t         seed,
    GraspOptions          options) {
  const Graph                   g(adj);
  datamunge_algorithms_GraspRun c{};
  base::check(datamunge_algorithms_grasp_max_cut_run(n, g.rows.data(), g.sizes.data(), adj.size(), iterations, alpha,
                                                     seed, c_options(options), &c));
  base::Handle<datamunge_algorithms_GraspRun, datamunge_algorithms_GraspRun_free> owned(&c);
  return take(c);
}
GraspTrace grasp_max_cut_trace(
    int                   n,
    const GraspAdjacency& adj,
    int                   iterations,
    double                alpha,
    std::uint64_t         seed,
    GraspOptions          options) {
  const Graph                     g(adj);
  datamunge_algorithms_GraspTrace c{};
  base::check(datamunge_algorithms_grasp_max_cut_trace(n, g.rows.data(), g.sizes.data(), adj.size(), iterations,
                                                       alpha, seed, c_options(options), &c));
  base::Handle<datamunge_algorithms_GraspTrace, datamunge_algorithms_GraspTrace_free> owned(&c);
  GraspTrace t;
  t.run              = take(c.run);
  t.captured_entries = c.captured_entries;
  t.construction.reserve(c.construction_count);
  for (std::size_t k = 0; k < c.construction_count; ++k) {
    const auto&       x = c.construction[k];
    GraspConstruction s;
    s.restart    = x.restart;
    s.step       = x.step;
    s.best_gain  = x.best_gain;
    s.worst_gain = x.worst_gain;
    s.threshold  = x.threshold;
    s.rng_before = x.rng_before;
    s.rng_after  = x.rng_after;
    s.pick       = x.pick;
    s.candidates.reserve(x.candidate_count);
    for (std::size_t i = 0; i < x.candidate_count; ++i) {
      const auto& d = c.candidates[x.candidate_offset + i];
      s.candidates.push_back({d.vertex, d.side, d.gain0, d.gain1, d.gain, d.in_rcl != 0});
    }
    t.construction.push_back(std::move(s));
  }
  t.flips.reserve(c.flip_count);
  for (std::size_t k = 0; k < c.flip_count; ++k) {
    const auto& f = c.flips[k];
    t.flips.push_back({f.restart, f.pass, f.vertex, f.before_side, f.delta, f.accepted != 0});
  }
  const auto n_vertices = static_cast<std::size_t>(n);
  t.restarts.reserve(c.restart_count);
  for (std::size_t k = 0; k < c.restart_count; ++k) {
    GraspRestart r;
    r.restart = c.restarts[k].restart;
    if (n_vertices) {
      r.constructed_side.assign(c.constructed_sides + k * n_vertices, c.constructed_sides + (k + 1) * n_vertices);
      r.final_side.assign(c.final_sides + k * n_vertices, c.final_sides + (k + 1) * n_vertices);
    }
    r.final_value   = c.restarts[k].final_value;
    r.best_value    = c.restarts[k].best_value;
    r.improved_best = c.restarts[k].improved_best != 0;
    t.restarts.push_back(std::move(r));
  }
  return t;
}
GraspAdjacency grasp_demo_graph() {
  datamunge_algorithms_GraspDemoGraph c;
  datamunge_algorithms_grasp_demo_graph(&c);
  GraspAdjacency adj(14);
  for (std::size_t i = 0; i < 14; ++i)
    for (std::size_t k = 0; k < c.row_sizes[i]; ++k)
      adj[i].push_back({c.rows[i][k].vertex, c.rows[i][k].weight});
  return adj;
}
GraspCutCheck grasp_cut_check(const GraspAdjacency& adj, const std::vector<int>& side) {
  const Graph                        g(adj);
  datamunge_algorithms_GraspCutCheck c{};
  base::check(datamunge_algorithms_grasp_cut_check(g.rows.data(), g.sizes.data(), adj.size(), side.data(), side.size(), &c));
  base::Handle<datamunge_algorithms_GraspCutCheck, datamunge_algorithms_GraspCutCheck_free> owned(&c);
  GraspCutCheck result;
  result.value = c.value;
  result.flip_gains.assign(c.flip_gains, c.flip_gains + c.n);
  result.tolerance_local = c.tolerance_local != 0;
  return result;
}
GraspExactCut grasp_exact_max_cut(const GraspAdjacency& adj, std::size_t max_partitions) {
  const Graph                        g(adj);
  datamunge_algorithms_GraspExactCut c{};
  base::check(datamunge_algorithms_grasp_exact_max_cut(g.rows.data(), g.sizes.data(), adj.size(), max_partitions, &c));
  base::Handle<datamunge_algorithms_GraspExactCut, datamunge_algorithms_GraspExactCut_free> owned(&c);
  GraspExactCut result;
  result.result.value = c.value;
  result.result.side.assign(c.side, c.side + c.n);
  result.partitions = c.partitions;
  return result;
}
} // namespace datamunge::algorithms
