/// @file huffman_analysis.cpp
/// @brief C++ adapters for native Huffman diagnostics and actual-tree diagrams.
#include <datamunge/algorithms/huffman_analysis.h>

#include <datamunge/algorithms/huffman_analysis.hpp>

#include "../plot/detail/diagram.hpp"

namespace datamunge::algorithms {

std::string huffman_example_text() {
  const auto text = datamunge_algorithms_huffman_example_text();
  return {text.data, text.size};
}

HuffmanSummary huffman_summary(
    const std::vector<std::uint64_t>& counts,
    const std::vector<int>&           lengths) {
  datamunge_algorithms_HuffmanSummary native{};
  base::check(datamunge_algorithms_huffman_summary(
      counts.data(), counts.size(), lengths.data(), lengths.size(), &native));
  return {native.active_symbols, native.entropy_bits, native.mean_bits, native.kraft_sum};
}

graphics::Diagram huffman_tree_diagram(const HuffmanCountsTrace& trace, std::size_t max_leaves) {
  const auto&                                        run = trace.run;
  std::vector<datamunge_algorithms_HuffmanCountNode> nodes;
  nodes.reserve(run.nodes.size());
  for (const auto& n : run.nodes)
    nodes.push_back({n.symbol, n.leaf, n.left, n.right});
  std::vector<datamunge_algorithms_HuffmanDiagramMerge> merges;
  merges.reserve(trace.merges.size());
  for (const auto& m : trace.merges)
    merges.push_back({m.left, m.right, m.parent, base::text(m.parent_weight)});
  datamunge_plot_Diagram* diagram = nullptr;
  base::check(datamunge_algorithms_huffman_tree_diagram(
      trace.counts.data(),
      trace.counts.size(),
      run.lengths.data(),
      run.lengths.size(),
      nodes.data(),
      nodes.size(),
      run.root,
      run.active_symbols,
      merges.data(),
      merges.size(),
      max_leaves,
      &diagram));
  return graphics::DiagramAccess::adopt(diagram);
}

} // namespace datamunge::algorithms
