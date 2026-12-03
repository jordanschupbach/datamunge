/// @file hopcroft_karp.cpp
/// @brief C++ API over the C implementation (datamunge/algorithms/hopcroft_karp.h).
#include <datamunge/algorithms/hopcroft_karp.h>
#include <datamunge/algorithms/hopcroft_karp.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
std::vector<std::size_t> flat(const std::vector<HopcroftKarpEdge>& edges) {
  std::vector<std::size_t> out;
  out.reserve(2 * edges.size());
  for (const auto& [u, v] : edges) out.push_back(u), out.push_back(v);
  return out;
}
std::vector<std::size_t> slice(const std::size_t* p, std::size_t n) {
  return n ? std::vector<std::size_t>(p, p + n) : std::vector<std::size_t>();
}
datamunge_algorithms_HopcroftKarpOptions c_options(const HopcroftKarpOptions& o) {
  return {o.max_vertices, o.max_edges, o.max_trace_entries};
}
HopcroftKarpRun take(const datamunge_algorithms_HopcroftKarpRun& c) {
  HopcroftKarpRun r;
  r.result.match_left           = slice(c.match_left, c.n_left);
  r.result.match_right          = slice(c.match_right, c.n_right);
  r.result.size                 = c.size;
  r.cover_left                  = slice(c.cover_left, c.cover_left_count);
  r.cover_right                 = slice(c.cover_right, c.cover_right_count);
  r.augmenting_phases           = c.augmenting_phases;
  r.work.adjacency_edges        = c.work.adjacency_edges;
  r.work.bfs_calls              = c.work.bfs_calls;
  r.work.initialized_left       = c.work.initialized_left;
  r.work.queue_pops             = c.work.queue_pops;
  r.work.bfs_edges              = c.work.bfs_edges;
  r.work.dfs_roots              = c.work.dfs_roots;
  r.work.dfs_edges              = c.work.dfs_edges;
  r.work.path_pairs_written     = c.work.path_pairs_written;
  r.work.max_path_left_vertices = c.work.max_path_left_vertices;
  return r;
}
} // namespace
BipartiteMatchingResult
hopcroft_karp(std::size_t nl, std::size_t nr, const std::vector<HopcroftKarpEdge>& edges) {
  return hopcroft_karp_run(nl, nr, edges, {0, 0, 0}).result;
}
HopcroftKarpRun hopcroft_karp_run(
    std::size_t                          nl,
    std::size_t                          nr,
    const std::vector<HopcroftKarpEdge>& edges,
    HopcroftKarpOptions                  options) {
  const auto e = flat(edges);
  datamunge_algorithms_HopcroftKarpRun c{};
  base::check(datamunge_algorithms_hopcroft_karp_run(nl, nr, e.data(), edges.size(), c_options(options), &c));
  base::Handle<datamunge_algorithms_HopcroftKarpRun, datamunge_algorithms_HopcroftKarpRun_free> owned(&c);
  return take(c);
}
HopcroftKarpTrace hopcroft_karp_trace(
    std::size_t                          nl,
    std::size_t                          nr,
    const std::vector<HopcroftKarpEdge>& edges,
    HopcroftKarpOptions                  options) {
  const auto e = flat(edges);
  datamunge_algorithms_HopcroftKarpTrace c{};
  base::check(datamunge_algorithms_hopcroft_karp_trace(nl, nr, e.data(), edges.size(), c_options(options), &c));
  base::Handle<datamunge_algorithms_HopcroftKarpTrace, datamunge_algorithms_HopcroftKarpTrace_free> owned(&c);
  HopcroftKarpTrace t;
  t.run = take(c.run);
  t.phases.reserve(c.phase_count);
  for (std::size_t k = 0; k < c.phase_count; ++k) {
    const auto&       p = c.phases[k];
    HopcroftKarpPhase q;
    q.bfs_index      = p.bfs_index;
    q.left_distance  = slice(c.phase_distances ? c.phase_distances + k * nl : nullptr, nl);
    q.shortest_pairs = p.shortest_pairs;
    q.augmentations.reserve(p.augmentation_count);
    for (std::size_t a = 0; a < p.augmentation_count; ++a) {
      const auto& path = c.augmentations[p.first_augmentation + a];
      q.augmentations.push_back(
          {slice(c.path_left + path.offset, path.length), slice(c.path_right + path.offset, path.length)});
    }
    t.phases.push_back(std::move(q));
  }
  t.captured_entries = c.captured_entries;
  return t;
}
} // namespace datamunge::algorithms
