/// @file substrings.cpp
/// @brief C++ API over the C suffix trees (datamunge/algorithms/substrings.h).
#include <datamunge/algorithms/substrings.h>
#include <datamunge/algorithms/substrings.hpp>

#include "../plot/detail/builder.hpp"
#include <datamunge/base/bridge.hpp>

#include <cstddef>
#include <string>
#include <vector>

namespace datamunge::algorithms {
namespace {
/// @brief Flat C copy of a C++ tree (children in map order).
struct Flat {
  std::vector<datamunge_algorithms_SuffixTreeNode> nodes;
  std::vector<int>                                 keys, kids;
  datamunge_algorithms_SuffixTree                  view{};
  explicit Flat(const SuffixTree& tree) {
    nodes.reserve(tree.nodes.size());
    for (const auto& nd : tree.nodes) {
      nodes.push_back({nd.start, nd.end, nd.suffix_link, keys.size(), nd.children.size()});
      for (const auto& [k, v] : nd.children) {
        keys.push_back(k);
        kids.push_back(v);
      }
    }
    view = {tree.text.data(), tree.text.size(), nodes.data(), nodes.size(), keys.data(), kids.data()};
  }
};
} // namespace

SuffixTreeWork build_suffix_tree_work(const std::string& text) {
  datamunge_algorithms_SuffixTreeWork w{};
  base::check(datamunge_algorithms_build_suffix_tree_work(text.data(), text.size(), &w));
  struct Owner {
    datamunge_algorithms_SuffixTreeWork* p;
    ~Owner() { datamunge_algorithms_SuffixTreeWork_free(p); }
  } owner{&w};
  SuffixTreeWork work;
  work.tree.text = text;
  work.tree.nodes.reserve(w.nnodes);
  for (std::size_t i = 0; i < w.nnodes; ++i) {
    const auto& nd = w.nodes[i];
    SuffixTreeNode node{nd.start, nd.end, nd.suffix_link, {}};
    for (std::size_t c = 0; c < nd.nchildren; ++c)
      node.children.emplace_hint(node.children.end(), w.child_keys[nd.first_child + c],
                                 w.child_nodes[nd.first_child + c]);
    work.tree.nodes.push_back(std::move(node));
  }
  work.phases     = w.phases;
  work.extensions = w.extensions;
  work.splits     = w.splits;
  work.walk_downs = w.walk_downs;
  work.nodes_after_phase.assign(w.nodes_after_phase, w.nodes_after_phase + w.phases);
  return work;
}

SuffixTree build_suffix_tree(const std::string& text) { return build_suffix_tree_work(text).tree; }

bool suffix_tree_contains(const SuffixTree& tree, const std::string& pattern) {
  if (pattern.empty())
    return true;
  const Flat flat(tree);
  return datamunge_algorithms_suffix_tree_contains(&flat.view, pattern.data(), pattern.size()) != 0;
}

std::size_t distinct_substring_count(const SuffixTree& tree) {
  const Flat flat(tree);
  return datamunge_algorithms_distinct_substring_count(&flat.view);
}

graphics::RPlot suffix_tree_plot(const SuffixTree& tree) {
  const Flat flat(tree);
  auto       p = graphics::RPlot::create();
  {
    graphics::detail::Builder b(p);
    base::check(datamunge_algorithms_suffix_tree_plot(b.c(), &flat.view));
  }
  return p;
}
} // namespace datamunge::algorithms
