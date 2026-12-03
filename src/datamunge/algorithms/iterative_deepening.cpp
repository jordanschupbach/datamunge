/// @file iterative_deepening.cpp
/// @brief C++ API over the C implementation (datamunge/algorithms/iterative_deepening.h).
#include <datamunge/algorithms/iterative_deepening.h>
#include <datamunge/algorithms/iterative_deepening.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
/// @brief Helpers for iterative_deepening.cpp.
namespace {
/// @brief Interleaved (u, v) copy of an edge list.
/// @param edges Borrowed endpoint pairs.
/// @return Owned flat copy.
std::vector<std::size_t> flat(const std::vector<std::pair<std::size_t, std::size_t>>& edges) {
  std::vector<std::size_t> out;
  out.reserve(2 * edges.size());
  for (const auto& [u, v] : edges)
    out.push_back(u), out.push_back(v);
  return out;
}
/// @brief Converts a C path result.
/// @param c Borrowed C result.
/// @return Owned C++ result.
BasicPathResult convert(const datamunge_algorithms_BasicPathResult& c) {
  BasicPathResult r;
  if (c.path_size)
    r.path.assign(c.path, c.path + c.path_size);
  r.expanded = c.expanded;
  r.found    = c.found;
  return r;
}
/// @brief Converts a C run.
/// @param c Borrowed C run.
/// @return Owned C++ run.
DeepeningRun convert(const datamunge_algorithms_DeepeningRun& c) {
  DeepeningRun r;
  r.result = convert(c.result);
  r.passes.reserve(c.pass_count);
  for (std::size_t k = 0; k < c.pass_count; ++k) {
    const auto& p = c.passes[k];
    r.passes.push_back(
        {p.limit, p.entered, p.edges_examined, p.cycle_skips, p.cutoffs, p.maximum_stack, p.found});
  }
  r.effective_max_depth = c.effective_max_depth;
  return r;
}
/// @brief C options of @p o.
/// @param o C++ options.
/// @return Same values.
datamunge_algorithms_DeepeningOptions coptions(DeepeningOptions o) {
  return {o.max_vertices, o.max_edges, o.max_events};
}
} // namespace
BasicPathResult iterative_deepening_dfs(
    std::size_t                                             n,
    const std::vector<std::pair<std::size_t, std::size_t>>& edges,
    std::size_t                                             start,
    std::size_t                                             goal,
    std::size_t                                             maximum) {
  const auto e = flat(edges);
  struct Owner {
    datamunge_algorithms_BasicPathResult c{};
    ~Owner() { datamunge_algorithms_BasicPathResult_free(&c); }
  } owner;
  base::check(datamunge_algorithms_iterative_deepening_dfs(
      n, e.data(), edges.size(), start, goal, maximum, &owner.c));
  return convert(owner.c);
}
DeepeningRun iterative_deepening_dfs_run(
    std::size_t                                             n,
    const std::vector<std::pair<std::size_t, std::size_t>>& edges,
    std::size_t                                             start,
    std::size_t                                             goal,
    std::size_t                                             maximum,
    DeepeningOptions                                        options) {
  const auto e = flat(edges);
  struct Owner {
    datamunge_algorithms_DeepeningRun c{};
    ~Owner() { datamunge_algorithms_DeepeningRun_free(&c); }
  } owner;
  base::check(datamunge_algorithms_iterative_deepening_dfs_run(
      n, e.data(), edges.size(), start, goal, maximum, coptions(options), &owner.c));
  return convert(owner.c);
}
DeepeningTrace iterative_deepening_dfs_trace(
    std::size_t                                             n,
    const std::vector<std::pair<std::size_t, std::size_t>>& edges,
    std::size_t                                             start,
    std::size_t                                             goal,
    std::size_t                                             maximum,
    DeepeningOptions                                        options) {
  const auto e = flat(edges);
  struct Owner {
    datamunge_algorithms_DeepeningTrace c{};
    ~Owner() { datamunge_algorithms_DeepeningTrace_free(&c); }
  } owner;
  base::check(datamunge_algorithms_iterative_deepening_dfs_trace(
      n, e.data(), edges.size(), start, goal, maximum, coptions(options), &owner.c));
  const auto&    c = owner.c;
  DeepeningTrace t;
  t.run   = convert(c.run);
  t.n     = c.n;
  t.start = c.start;
  t.goal  = c.goal;
  t.edges.reserve(c.edge_count);
  for (std::size_t k = 0; k < c.edge_count; ++k)
    t.edges.emplace_back(c.edges[2 * k], c.edges[2 * k + 1]);
  t.events.reserve(c.event_count);
  for (std::size_t k = 0; k < c.event_count; ++k) {
    const auto& ev = c.events[k];
    t.events.push_back({static_cast<DeepeningEventKind>(ev.kind),
                        ev.limit,
                        ev.vertex,
                        ev.depth,
                        ev.neighbor,
                        ev.edge_index,
                        ev.cycle_blocked});
  }
  return t;
}
} // namespace datamunge::algorithms
