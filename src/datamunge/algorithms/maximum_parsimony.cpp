/// @file maximum_parsimony.cpp
/// @brief C++ wrapper over the C Fitch parsimony producer (datamunge/algorithms/maximum_parsimony.h).

#include <datamunge/algorithms/maximum_parsimony.h>
#include <datamunge/algorithms/maximum_parsimony.hpp>
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {
namespace {
/// @brief Flat C view of a C++ tree.
struct CTree {
  std::vector<int>                   pairs; ///< Flattened child pairs.
  datamunge_algorithms_ParsimonyTree view{}; ///< Non-owning C tree over pairs.
  explicit CTree(const ParsimonyTree& t) {
    pairs.reserve(2 * t.children.size());
    for (const auto& [l, r] : t.children) {
      pairs.push_back(l);
      pairs.push_back(r);
    }
    view.root       = t.root;
    view.children   = pairs.data();
    view.node_count = t.children.size();
  }
};
/// @brief Rebuilds a C++ tree.
ParsimonyTree to_cpp(const datamunge_algorithms_ParsimonyTree& t) {
  ParsimonyTree out;
  out.root = t.root;
  out.children.reserve(t.node_count);
  for (std::size_t i = 0; i < t.node_count; ++i)
    out.children.emplace_back(t.children[2 * i], t.children[2 * i + 1]);
  return out;
}
/// @brief Copies a C analysis.
FitchAnalysis from_c(const datamunge_algorithms_FitchAnalysis& a) {
  FitchAnalysis out;
  out.score = a.score;
  out.masks.assign(a.masks, a.masks + a.node_count);
  out.states.assign(a.states, a.states + a.node_count);
  out.work = {a.work.nodes, a.work.leaves, a.work.intersections, a.work.unions, a.work.edges, a.work.changes};
  return out;
}
/// @brief Column pointer/length views.
struct Columns {
  std::vector<const int*>  data;  ///< Column pointers.
  std::vector<std::size_t> sizes; ///< Column lengths.
  explicit Columns(const std::vector<std::vector<int>>& cols) {
    for (const auto& c : cols) {
      data.push_back(c.data());
      sizes.push_back(c.size());
    }
  }
};
} // namespace
FitchAnalysis fitch_analyze(const ParsimonyTree& tree, const std::vector<int>& states) {
  const CTree t(tree);
  struct Owner {
    datamunge_algorithms_FitchAnalysis a{};
    ~Owner() { datamunge_algorithms_FitchAnalysis_free(&a); }
  } o;
  base::check(datamunge_algorithms_fitch_analyze(&t.view, states.data(), states.size(), &o.a));
  return from_c(o.a);
}
FitchTrace
fitch_trace(const ParsimonyTree& tree, const std::vector<int>& states, std::size_t limit) {
  const CTree t(tree);
  struct Owner {
    datamunge_algorithms_FitchTrace t{};
    ~Owner() { datamunge_algorithms_FitchTrace_free(&t); }
  } o;
  base::check(datamunge_algorithms_fitch_trace(&t.view, states.data(), states.size(), limit, &o.t));
  FitchTrace out;
  out.tree = to_cpp(o.t.tree);
  out.leaf_states.assign(o.t.leaf_states, o.t.leaf_states + o.t.tree.node_count);
  out.analysis = from_c(o.t.analysis);
  out.steps.reserve(o.t.step_count);
  for (std::size_t k = 0; k < o.t.step_count; ++k) {
    const auto& s = o.t.steps[k];
    out.steps.push_back({s.node, s.left, s.right, s.left_mask, s.right_mask, s.intersection, s.mask, s.before, s.after});
  }
  out.edges.reserve(o.t.edge_count);
  for (std::size_t k = 0; k < o.t.edge_count; ++k) {
    const auto& e = o.t.edges[k];
    out.edges.push_back({e.parent, e.child, e.parent_state, e.child_state, e.changed});
  }
  out.captured_entries = o.t.captured_entries;
  return out;
}
int fitch_small_parsimony(const ParsimonyTree& tree, const std::vector<int>& states) {
  return fitch_analyze(tree, states).score;
}
std::vector<int> parsimony_site_scores(
    const ParsimonyTree&                 tree,
    const std::vector<std::vector<int>>& states) {
  const CTree      t(tree);
  const Columns    c(states);
  std::vector<int> out(states.size());
  base::check(datamunge_algorithms_parsimony_site_scores(&t.view, c.data.data(), c.sizes.data(), states.size(),
                                                         out.data()));
  return out;
}
int parsimony_score(const ParsimonyTree& tree, const std::vector<std::vector<int>>& states) {
  const CTree   t(tree);
  const Columns c(states);
  int           total = 0;
  base::check(
      datamunge_algorithms_parsimony_score(&t.view, c.data.data(), c.sizes.data(), states.size(), &total));
  return total;
}
ParsimonyTree parsimony_four_taxon_tree(int a, int b, int c, int d) {
  struct Owner {
    datamunge_algorithms_ParsimonyTree t{};
    ~Owner() { datamunge_algorithms_ParsimonyTree_free(&t); }
  } o;
  base::check(datamunge_algorithms_parsimony_four_taxon_tree(a, b, c, d, &o.t));
  return to_cpp(o.t);
}
std::vector<int> parsimony_four_taxon_column(std::array<int, 4> states) {
  std::vector<int> out(7);
  base::check(datamunge_algorithms_parsimony_four_taxon_column(states.data(), out.data()));
  return out;
}
std::vector<std::vector<int>> parsimony_demo_columns() {
  std::size_t                   n = 0;
  const int*                    p = datamunge_algorithms_parsimony_demo_columns(&n);
  std::vector<std::vector<int>> out;
  for (std::size_t k = 0; k < n; ++k)
    out.emplace_back(p + 7 * k, p + 7 * (k + 1));
  return out;
}
} // namespace datamunge::algorithms
