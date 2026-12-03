/// @file sss_star.cpp
/// @brief C++ API over the C SSS* driver (datamunge/algorithms/sss_star.h).
#include <datamunge/algorithms/sss_star.h>
#include <datamunge/algorithms/sss_star.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
/// @brief Translation-unit-private tree conversions.
namespace {
using CNode = datamunge_algorithms_GameNode;
/// @brief Writes @p node into slot @p slot, its children in a fresh contiguous block.
void flatten(const GameNode& node, std::vector<CNode>& out, std::size_t slot) {
  out[slot] = {node.leaf, node.value, 0, node.children.size()};
  if (node.children.empty())
    return;
  const std::size_t first = out.size();
  out[slot].first_child   = first;
  out.resize(first + node.children.size());
  for (std::size_t c = 0; c < node.children.size(); ++c)
    flatten(node.children[c], out, first + c);
}
/// @brief Rebuilds the owned subtree at flat index @p i.
GameNode rebuild(const datamunge_algorithms_GameTree& t, std::size_t i) {
  const CNode& n = t.nodes[i];
  GameNode     out;
  out.leaf  = n.leaf;
  out.value = n.value;
  out.children.reserve(n.child_count);
  for (std::size_t c = 0; c < n.child_count; ++c)
    out.children.push_back(rebuild(t, n.first_child + c));
  return out;
}
/// @brief Converts a C game result.
GameResult convert(const datamunge_algorithms_GameResult& r) {
  GameResult out;
  out.value            = r.value;
  out.leaves_evaluated = r.leaves_evaluated;
  out.nodes_visited    = r.nodes_visited;
  out.cutoffs          = r.cutoffs;
  out.best_child       = r.best_child;
  return out;
}
/// @brief Runs the C driver on a flat copy of @p root and converts its result.
SSSRun
run(const GameNode& root, bool maximizing, double resolution, const SSSOptions& o, bool capture) {
  std::vector<CNode> nodes(1);
  flatten(root, nodes, 0);
  const datamunge_algorithms_GameTree   tree{nodes.data(), nodes.size()};
  const datamunge_algorithms_SSSOptions c{o.max_nodes, o.max_depth, o.max_probes, o.max_search_visits, o.max_records};
  datamunge_algorithms_SSSRun           t{};
  base::check(datamunge_algorithms_sss_star_run(&tree, maximizing, resolution, &c, capture, &t));
  struct Owner {
    datamunge_algorithms_SSSRun* p;
    ~Owner() { datamunge_algorithms_SSSRun_free(p); }
  } owner{&t};
  SSSRun r;
  r.result               = convert(t.result);
  r.converged            = t.converged;
  r.lower                = t.lower;
  r.upper                = t.upper;
  r.preflight_nodes      = t.preflight_nodes;
  r.preflight_leaf_reads = t.preflight_leaf_reads;
  r.table_hits           = t.table_hits;
  r.probes               = t.probes;
  r.history.reserve(t.history_count);
  for (std::size_t i = 0; i < t.history_count; ++i) {
    const auto& p = t.history[i];
    r.history.push_back({p.index, p.alpha, p.beta, p.value, p.lower, p.upper, p.search_leaf_reads,
                         p.search_visits, p.table_entries});
  }
  r.bounds.reserve(t.bound_count);
  for (std::size_t i = 0; i < t.bound_count; ++i)
    r.bounds.push_back({t.bounds[i].node, t.bounds[i].lower, t.bounds[i].upper});
  return r;
}
} // namespace
SSSRun sss_star_run(const GameNode& root, bool max, double resolution, const SSSOptions& o) {
  return run(root, max, resolution, o, false);
}
SSSRun sss_star_trace(const GameNode& root, bool max, double resolution, const SSSOptions& o) {
  return run(root, max, resolution, o, true);
}
GameResult sss_star(const GameNode& root, bool max, double resolution) {
  auto r = sss_star_run(root, max, resolution);
  if (!r.converged)
    throw std::runtime_error("SSS: unresolved probe cap");
  return r.result;
}
GameNode sss_example_tree(int depth, std::uint32_t seed, std::size_t cap) {
  datamunge_algorithms_GameTree t{};
  base::check(datamunge_algorithms_sss_example_tree(depth, seed, cap, &t));
  struct Owner {
    datamunge_algorithms_GameTree* p;
    ~Owner() { datamunge_algorithms_GameTree_free(p); }
  } owner{&t};
  return rebuild(t, 0);
}
} // namespace datamunge::algorithms
