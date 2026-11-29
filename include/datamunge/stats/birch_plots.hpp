#pragma once
/// @file birch_plots.hpp
/// @brief Drawing of a BIRCH cluster-feature tree.

#include <datamunge/plot/plot.hpp>
#include <datamunge/stats/birch.hpp>

#include <cstddef>
#include <vector>

namespace datamunge::stats {

/// @brief Draws a BIRCH cluster-feature tree: leaf subclusters along the x axis in traversal
///        order, tree depth downward, every entry as a disc whose area is proportional to its
///        observation count, and edges from each entry to its parent (and from root entries to a
///        single root disc).
///
/// Leaf discs are coloured by their global cluster when @p leaf_labels is given (e.g.
/// BirchPartition::leaf_labels), and grey otherwise; inner entries are dark. The subtitle reads
/// "height H; E entries; L leaf subclusters holding N observations (largest S, median M)".
/// @param entries Birch::tree_entries().
/// @param leaf_labels Optional global label per leaf subcluster.
/// @return The plot.
/// @throws std::invalid_argument If @p entries is empty, a parent index is invalid, or the label count differs from the leaf count.
/// @par Example
/// @code
/// dm::stats::Birch tree(1, {.threshold = .2, .branching_factor = 2});
/// tree.partial_fit(dm::linalg::DenseMatrix<double>(3, 1, {0, 4, 8}));
/// std::println("{}", dm::stats::plot_birch_tree(tree.tree_entries()).subtitle_text()); // height 2; 5 entries; 3 leaf subclusters holding 3 observations (largest 1, median 1)
/// @endcode
/// @par References
/// - T. Zhang, R. Ramakrishnan and M. Livny (1996). BIRCH: an efficient data clustering method for very large databases. SIGMOD '96, 103–114.
/// @see Birch::tree_entries(), Birch::cluster_leaves()
[[nodiscard]] graphics::RPlot plot_birch_tree(const std::vector<BirchTreeEntry>& entries, const std::vector<std::size_t>& leaf_labels = {});

} // namespace datamunge::stats
