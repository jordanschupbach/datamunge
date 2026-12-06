#pragma once
/// @file iterative_deepening_analysis.hpp
/// @brief Bounded complete-tree controls and actual-pass method diagrams for IDDFS.
#include <datamunge/algorithms/iterative_deepening.hpp>
#include <datamunge/plot/diagram.hpp>
#include <format>
#include <limits>
#include <stdexcept>
namespace datamunge::algorithms {
/// @brief Owned complete rooted b-ary directed tree with the last leaf as goal.
/// Vertices have breadth-first integer ids, root zero. Children retain increasing
/// id order. Depth zero is the singleton root/goal. No external data or RNG.
/// @par Example
/// @code
/// const auto t=dm::algorithms::deepening_tree(2,2);
/// std::print("{} {}\n",t.n,t.goal); // 7 6
/// @endcode
/// @see deepening_tree()
struct DeepeningTree {
  std::size_t n{0}; ///< Complete tree vertex count.
  std::vector<std::pair<std::size_t, std::size_t>>
              edges;    ///< Owned root-to-child arcs in increasing child-id order.
  std::size_t goal{0};  ///< Rightmost deepest leaf id, n-1 after successful construction.
  std::size_t depth{0}; ///< Complete tree edge depth.
};
/// @brief Construct a complete finite b-ary tree without truncating a requested level.
/// Complete count arithmetic and optional vertex cap precede any output allocation.
/// b=1 gives a chain; b=0 is rejected. O(n) time/owned storage; no shared state,
/// retained references or caller mutation. This deterministic control is not a
/// model of arbitrary finite-graph search work or elapsed runtime.
/// @param branching Positive child count per internal node.
/// @param depth Complete edge depth, zero for a singleton.
/// @param max_vertices Complete output count cap, default million; zero disables optional cap.
/// @return Owned full tree, root zero, goal last id.
/// @throws std::invalid_argument On zero branching.
/// @throws std::length_error On count overflow, enabled complete cap or exhausted capacity.
/// @throws std::bad_alloc On allocation failure.
/// @par Example
/// @code
/// const auto t=dm::algorithms::deepening_tree(2,3);
/// const auto r=dm::algorithms::iterative_deepening_dfs_run(t.n,t.edges,0,t.goal,t.depth);
/// std::print("{} {}\n",t.n,r.result.expanded); // 15 26
/// @endcode
/// @see DeepeningTree, iterative_deepening_dfs_run()
DeepeningTree
deepening_tree(std::size_t branching, std::size_t depth, std::size_t max_vertices = 1000000);
/// @brief Draw actual pass summaries without rerunning depth-limited searches.
/// One box per supplied pass shows limit, entries, cutoffs and found status.
/// Checks consecutive limits, basic scalar consistency, terminal-found placement
/// and the sum of entries against result.expanded; not a proof of an edited
/// record's graph origin. O(P+path length) work/label storage, no retained
/// references or caller mutation. Complete pass display quota precedes layout.
/// @param run Borrowed actual final result/pass summaries.
/// @param max_passes Complete displayed-pass cap, default 12; zero disables.
/// @return Owned fitted native Diagram with chronological pass arrows.
/// @throws std::invalid_argument On empty/inconsistent summaries or found/path shape.
/// @throws std::length_error On count overflow or exceeded nonzero display quota.
/// @throws std::bad_alloc On allocation failure.
/// @par Example
/// @code
/// const auto r=dm::algorithms::iterative_deepening_dfs_run(2,{{0,1}},0,1,1);
/// std::print("{}\n",dm::algorithms::deepening_pass_diagram(r).to_svg().empty()); // false
/// @endcode
/// @see DeepeningRun, iterative_deepening_dfs_trace()
graphics::Diagram deepening_pass_diagram(
    const DeepeningRun& run,
    std::size_t         max_passes = 12);
} // namespace datamunge::algorithms
