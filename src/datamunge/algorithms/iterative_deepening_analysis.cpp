/// @file iterative_deepening_analysis.cpp
/// @brief C++ ownership adapters for complete trees and pass diagrams.
#include <datamunge/algorithms/iterative_deepening_analysis.h>

#include <datamunge/algorithms/iterative_deepening_analysis.hpp>

#include "../plot/detail/diagram.hpp"

namespace datamunge::algorithms {

DeepeningTree deepening_tree(std::size_t branching, std::size_t depth, std::size_t max_vertices) {
  using Native = datamunge_algorithms_DeepeningTree;
  Native native{};
  base::check(datamunge_algorithms_deepening_tree(branching, depth, max_vertices, &native));
  const base::Handle<Native, datamunge_algorithms_DeepeningTree_free> owner(&native);
  DeepeningTree tree{native.n, {}, native.goal, native.depth};
  tree.edges.reserve(native.n - 1);
  for (std::size_t i = 0; i < native.n - 1; ++i)
    tree.edges.emplace_back(native.edges[2 * i], native.edges[2 * i + 1]);
  return tree;
}

graphics::Diagram deepening_pass_diagram(const DeepeningRun& run, std::size_t max_passes) {
  std::vector<datamunge_algorithms_DeepeningPass> passes;
  passes.reserve(run.passes.size());
  for (const auto& p : run.passes)
    passes.push_back(
        {p.limit, p.entered, p.edges_examined, p.cycle_skips, p.cutoffs, p.maximum_stack, p.found});
  datamunge_plot_Diagram* diagram = nullptr;
  base::check(datamunge_algorithms_deepening_pass_diagram(
      passes.data(),
      passes.size(),
      run.result.expanded,
      run.result.found,
      run.result.path.size(),
      max_passes,
      &diagram));
  return graphics::DiagramAccess::adopt(diagram);
}

} // namespace datamunge::algorithms
