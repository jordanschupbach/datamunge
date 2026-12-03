/// @file prufer.cpp
/// @brief C++ API over the C Prüfer coding (datamunge/algorithms/prufer.h).
#include <datamunge/algorithms/prufer.h>
#include <datamunge/algorithms/prufer.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
/// @brief Flattens edge pairs.
/// @param edges The edges.
/// @return 2 * edges.size() endpoints.
std::vector<std::size_t> flat(const std::vector<std::pair<std::size_t, std::size_t>>& edges) {
  std::vector<std::size_t> out;
  out.reserve(2 * edges.size());
  for (const auto& [u, v] : edges) {
    out.push_back(u);
    out.push_back(v);
  }
  return out;
}
/// @brief Copies C steps and their leaf snapshots.
/// @param steps The C steps.
/// @param count Number of steps.
/// @param pool The snapshot pool.
/// @return The C++ steps.
std::vector<PruferStep> to_steps(const datamunge_algorithms_PruferStep* steps, std::size_t count,
                                 const std::size_t* pool) {
  std::vector<PruferStep> out;
  out.reserve(count);
  for (std::size_t i = 0; i < count; ++i) {
    const auto& s = steps[i];
    out.push_back({s.leaf, s.neighbor, s.neighbor_degree_before, s.neighbor_degree_after, s.final_edge,
                   std::vector<std::size_t>(pool + s.before_offset, pool + s.before_offset + s.before_size),
                   std::vector<std::size_t>(pool + s.after_offset, pool + s.after_offset + s.after_size)});
  }
  return out;
}
/// @brief Converts and releases a C encoding.
/// @param e The C encoding (freed here).
/// @return The C++ encoding.
PruferEncoding take(datamunge_algorithms_PruferEncoding& e) {
  struct Owner {
    datamunge_algorithms_PruferEncoding* p;
    ~Owner() { datamunge_algorithms_PruferEncoding_free(p); }
  } owner{&e};
  PruferEncoding r;
  r.sequence.assign(e.sequence, e.sequence + e.sequence_size);
  r.survivors = {e.survivors[0], e.survivors[1]};
  r.initial_leaves.assign(e.initial_leaves, e.initial_leaves + e.initial_size);
  r.steps                      = to_steps(e.steps, e.step_count, e.leaf_pool);
  r.adjacency_entries_examined = e.adjacency_entries_examined;
  return r;
}
/// @brief Converts and releases a C decoding.
/// @param d The C decoding (freed here).
/// @return The C++ decoding.
PruferDecoding take(datamunge_algorithms_PruferDecoding& d) {
  struct Owner {
    datamunge_algorithms_PruferDecoding* p;
    ~Owner() { datamunge_algorithms_PruferDecoding_free(p); }
  } owner{&d};
  PruferDecoding r;
  r.edges.reserve(d.edge_count);
  for (std::size_t k = 0; k < d.edge_count; ++k)
    r.edges.emplace_back(d.edges[2 * k], d.edges[2 * k + 1]);
  r.initial_leaves.assign(d.initial_leaves, d.initial_leaves + d.initial_size);
  r.steps = to_steps(d.steps, d.step_count, d.leaf_pool);
  return r;
}
} // namespace
std::vector<std::size_t> tree_to_prufer(
    std::size_t                                             n,
    const std::vector<std::pair<std::size_t, std::size_t>>& tree_edges) {
  const auto                          e = flat(tree_edges);
  datamunge_algorithms_PruferEncoding c{};
  base::check(datamunge_algorithms_tree_to_prufer(n, e.data(), tree_edges.size(), &c));
  return take(c).sequence;
}
PruferEncoding tree_to_prufer_trace(
    std::size_t                                             n,
    const std::vector<std::pair<std::size_t, std::size_t>>& tree_edges,
    PruferOptions                                           options) {
  const auto                          e = flat(tree_edges);
  datamunge_algorithms_PruferEncoding c{};
  base::check(datamunge_algorithms_tree_to_prufer_trace(n, e.data(), tree_edges.size(),
                                                        {options.max_vertices, options.max_trace_entries}, &c));
  return take(c);
}
std::vector<std::pair<std::size_t, std::size_t>> prufer_to_tree(const std::vector<std::size_t>& sequence) {
  datamunge_algorithms_PruferDecoding c{};
  base::check(datamunge_algorithms_prufer_to_tree(sequence.data(), sequence.size(), &c));
  return take(c).edges;
}
PruferDecoding prufer_to_tree_trace(const std::vector<std::size_t>& sequence, PruferOptions options) {
  datamunge_algorithms_PruferDecoding c{};
  base::check(datamunge_algorithms_prufer_to_tree_trace(sequence.data(), sequence.size(),
                                                        {options.max_vertices, options.max_trace_entries}, &c));
  return take(c);
}
PruferEnumeration prufer_enumeration(std::size_t n, std::size_t max_sequences) {
  datamunge_algorithms_PruferEnumeration c{};
  base::check(datamunge_algorithms_prufer_enumeration(n, max_sequences, &c));
  return {c.vertices, c.sequences, c.distinct_trees, c.cayley_count};
}
} // namespace datamunge::algorithms
