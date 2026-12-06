#pragma once
/// @file dendrogram_plots.hpp
/// @brief Dendrogram geometry for any merge history, and a heatmap with row and column dendrograms.

#include <datamunge/plot/plot.hpp>
#include <datamunge/stats/agglomerative_clustering.hpp>

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

namespace datamunge::stats {

/// @brief A merge history in the AgglomerativeClustering convention: ids 0 … n−1 are leaves and
///        id n + t is the cluster made by merge t.
using MergeHistory = std::vector<AgglomerativeClustering::Merge>;

/// @brief Leaf order of a dendrogram: a depth-first walk from the last merge, visiting
///        cluster_a before cluster_b.
/// @param merges Merge history of @p leaves observations (leaves − 1 merges).
/// @param leaves Number of observations.
/// @return The leaves, left to right.
/// @throws std::invalid_argument If the history does not have leaves − 1 merges, a child id is invalid,
///         or a node is used as a child more than once.
/// @par Example
/// @code
/// const dm::stats::MergeHistory m{{2, 0, 1.0, 2}, {1, 3, 4.0, 3}};
/// std::println("{}", dm::stats::dendrogram_order(m, 3)); // [1, 2, 0]
/// @endcode
/// @see add_dendrogram()
[[nodiscard]] std::vector<std::size_t> dendrogram_order(const MergeHistory& merges, std::size_t leaves);

/// @brief Where add_dendrogram() puts the tree relative to its leaves.
enum class DendrogramSide {
  Left, ///< Leaves on the y axis with the first at the top, tree growing to smaller x.
  Top,  ///< Leaves along the x axis at positions 0 … n−1, tree growing to larger y.
  Bottom, ///< Leaves along the x axis, tree growing downward from the leaves (smaller y).
  Right   ///< Leaves along the y axis like Left, tree growing to larger x.
};

/// @brief Draws a dendrogram as line segments on an existing plot.
///
/// Leaf k of dendrogram_order() sits at position k (or n − 1 − k on the Left and Right sides, so the
/// first leaf is at the top, matching a heatmap's first row). Merge heights are mapped
/// linearly onto [@p base, @p base ± @p depth] in the growth direction. Each merge draws a bar
/// between its children's positions and two legs down to the children's heights.
/// @param plot Plot to draw on.
/// @param merges Merge history.
/// @param leaves Number of observations.
/// @param side Orientation.
/// @param base Coordinate of the leaves (height 0).
/// @param depth Extent of the tallest merge from @p base.
/// @param color Line colour.
/// @param width Line width.
/// @param merge_colors Optional colour per merge (overrides @p color for that merge's bar and legs).
/// @throws std::invalid_argument As dendrogram_order(), for a non-positive depth, or if merge_colors is neither empty nor one per merge.
/// @par Example
/// @code
/// auto plt = dm::graphics::RPlot::create();
/// dm::stats::add_dendrogram(plt, {{0, 1, 1.0, 2}, {2, 3, 3.0, 3}}, 3, dm::stats::DendrogramSide::Top, 0.0, 2.0);
/// std::println("{}", plt.series().size()); // 1
/// @endcode
/// @see dendrogram_order(), plot_clustered_heatmap()
void add_dendrogram(graphics::RPlot& plot, const MergeHistory& merges, std::size_t leaves, DendrogramSide side, double base,
                    double depth, graphics::RGBA color = {51, 65, 85}, double width = 1.2,
                    const std::vector<graphics::RGBA>& merge_colors = {});

/// @brief Cuts a merge history into @p k clusters by undoing its last k − 1 merges.
/// @param merges Merge history.
/// @param leaves Number of observations.
/// @param k Number of clusters (1 … leaves).
/// @return Cluster index per observation, numbered 0 … k−1 in dendrogram_order() (left to right).
/// @throws std::invalid_argument As dendrogram_order(), or for k outside 1 … leaves.
/// @par Example
/// @code
/// std::println("{}", dm::stats::cut_tree({{2, 3, 1.0, 2}, {0, 1, 2.0, 2}, {5, 4, 6.0, 4}}, 4, 2)); // [0, 0, 1, 1]
/// @endcode
/// @see plot_dendrogram_cut()
[[nodiscard]] std::vector<std::size_t> cut_tree(const MergeHistory& merges, std::size_t leaves, std::size_t k);

/// @brief Draws a dendrogram cut into @p k clusters: each cluster's branches in its own colour,
///        the merges above the cut in grey, and a grey line at the cut height.
///
/// The cut height is midway between the heights of merges n − k and n − k + 1 (1-based), the
/// band in which the tree has exactly k branches. For the singleton cut, the height is halfway
/// from zero to the first merge. The subtitle reads "k clusters at height H:
/// sizes a, b, …", followed by "; cophenetic correlation C" when @p cophenetic is given.
/// @param merges Merge history.
/// @param leaves Number of observations.
/// @param k Number of clusters (2 … leaves).
/// @param leaf_labels Optional label per observation, drawn under the leaves (empty: none).
/// @param cophenetic Optional cophenetic correlation to report (see cophenetic_correlation()).
/// @return The plot, leaves along the y axis (first leaf on top) and merge height along x.
/// @throws std::invalid_argument As cut_tree(), for k < 2, or for a leaf label count that differs from @p leaves.
/// @par Example
/// @code
/// const auto p = dm::stats::plot_dendrogram_cut({{2, 3, 1.0, 2}, {0, 1, 2.0, 2}, {5, 4, 6.0, 4}}, 4, 2);
/// std::println("{}", p.subtitle_text()); // 2 clusters at height 4: sizes 2, 2
/// @endcode
/// @see cut_tree(), cophenetic_correlation(), plot_tanglegram()
[[nodiscard]] graphics::RPlot plot_dendrogram_cut(const MergeHistory& merges, std::size_t leaves, std::size_t k,
                                                  const std::vector<std::string>& leaf_labels = {},
                                                  std::optional<double> cophenetic = std::nullopt);

/// @brief Reorders the children of every merge of @p tree so its leaf order follows @p reference
///        as closely as a child swap allows: at each merge, the child whose leaves have the smaller
///        mean position in @p reference comes first.
///
/// Only the drawing order changes; the topology and heights are untouched, so a tree compared
/// with another is not penalised for an arbitrary left–right choice.
/// @param tree Merge history to reorder.
/// @param leaves Number of observations.
/// @param reference Leaf order to follow (e.g. dendrogram_order() of another tree).
/// @return The reordered history.
/// @throws std::invalid_argument As dendrogram_order(), or if @p reference is not a permutation of the leaves.
/// @par Example
/// @code
/// const dm::stats::MergeHistory b{{2, 1, 1.0, 2}, {3, 0, 2.0, 3}};
/// std::println("{}", dm::stats::dendrogram_order(dm::stats::rotate_to_match(b, 3, {0, 1, 2}), 3)); // [0, 1, 2]
/// @endcode
/// @see entanglement(), plot_tanglegram()
[[nodiscard]] MergeHistory rotate_to_match(const MergeHistory& tree, std::size_t leaves, const std::vector<std::size_t>& reference);

/// @brief How differently two trees order the same leaves: Σ|pos₁(i) − pos₂(i)| divided by its
///        value when one order is the reverse of the other.
///
/// 0 means identical leaf orders; 1 means one is the reverse of the other. Leaf orders are those
/// of dendrogram_order(), so the value depends on how each tree's children are ordered, not only
/// on its topology.
/// @param a First merge history.
/// @param b Second merge history, of the same observations.
/// @param leaves Number of observations.
/// @return The entanglement, in [0, 1].
/// @throws std::invalid_argument As dendrogram_order() for either tree.
/// @par Example
/// @code
/// const dm::stats::MergeHistory a{{0, 1, 1.0, 2}, {3, 2, 2.0, 3}}, b{{2, 1, 1.0, 2}, {3, 0, 2.0, 3}};
/// std::println("{}", dm::stats::entanglement(a, b, 3)); // 1
/// @endcode
/// @par References
/// - T. Galili (2015). dendextend: an R package for visualizing, adjusting and comparing trees of
///   hierarchical clustering. Bioinformatics 31, 3718–3720. doi:10.1093/bioinformatics/btv428
/// @see plot_tanglegram()
[[nodiscard]] double entanglement(const MergeHistory& a, const MergeHistory& b, std::size_t leaves);

/// @brief Draws two trees of the same observations face to face, the first growing left and the
///        second growing right, with a line joining each observation's two leaves.
///
/// The second tree is first rotated with rotate_to_match() to follow the first tree's leaf order.
/// Lines are coloured by the first tree's @p k cluster cut, so a cluster that the second tree
/// scatters shows as fanning lines. The subtitle reads "entanglement E; K of N lines cross
/// another" (after rotation; pairs of lines cross when their leaves are in opposite orders).
/// @param a First merge history (left).
/// @param b Second merge history (right).
/// @param leaves Number of observations.
/// @param leaf_labels Optional label per observation (empty: none).
/// @param left_title Title over the left tree.
/// @param right_title Title over the right tree.
/// @param k Clusters of the first tree used to colour the lines (1 for one colour).
/// @return The plot.
/// @throws std::invalid_argument As dendrogram_order() for either tree, or as cut_tree().
/// @par Example
/// @code
/// const dm::stats::MergeHistory a{{0, 1, 1.0, 2}, {3, 2, 2.0, 3}};
/// std::println("{}", dm::stats::plot_tanglegram(a, a, 3).subtitle_text()); // entanglement 0; 0 of 3 lines cross another
/// @endcode
/// @see entanglement(), plot_dendrogram_cut()
[[nodiscard]] graphics::RPlot plot_tanglegram(const MergeHistory& a, const MergeHistory& b, std::size_t leaves,
                                              const std::vector<std::string>& leaf_labels = {}, const std::string& left_title = "tree 1",
                                              const std::string& right_title = "tree 2", std::size_t k = 1);

/// @brief Options for plot_clustered_heatmap().
struct ClusteredHeatmapOptions {
  LinkageCriterion linkage{LinkageCriterion::Average}; ///< Linkage for both the rows and the columns.
  bool standardize_columns{true};                     ///< Convert each column to z-scores (n − 1 SD) before clustering and colouring.
  std::string title{"Clustered heatmap"};             ///< Plot title.
  std::string color_bar_label{"z-score"};             ///< Colour-bar title.
};

/// @brief Draws a data matrix with its rows and columns reordered by hierarchical clustering,
///        with the row dendrogram on the left and the column dendrogram on top.
///
/// Rows are clustered on Euclidean distance between rows, and columns on Euclidean distance
/// between columns (of the standardised matrix, when standardising). Cells use a diverging scale
/// about 0 when standardising. The subtitle gives the linkage and the cophenetic correlation of
/// the row tree, "average linkage; row cophenetic correlation C".
/// @param values Matrix, one inner vector per row (at least 2 × 2).
/// @param row_labels One label per row.
/// @param col_labels One label per column.
/// @param options Linkage, standardisation and labels.
/// @return The plot.
/// @throws std::invalid_argument For a ragged or too small matrix, label counts that differ, or a constant column when standardising.
/// @par Example
/// @code
/// const auto p = dm::stats::plot_clustered_heatmap({{1, 2}, {1.1, 2.2}, {5, 1}}, {"a", "b", "c"}, {"x", "y"});
/// std::println("{}", p.subtitle_text().substr(0, 15)); // average linkage
/// @endcode
/// @par References
/// - M. B. Eisen, P. T. Spellman, P. O. Brown and D. Botstein (1998). Cluster analysis and display of
///   genome-wide expression patterns. PNAS 95, 14863–14868. doi:10.1073/pnas.95.25.14863
/// @see add_dendrogram(), cophenetic_correlation(), graphics::heatmap()
[[nodiscard]] graphics::RPlot plot_clustered_heatmap(const std::vector<std::vector<double>>& values, const std::vector<std::string>& row_labels,
                                                     const std::vector<std::string>& col_labels, const ClusteredHeatmapOptions& options = {});

/// @brief Correlation between the original Euclidean distances of the rows of @p data and their
///        cophenetic distances (the height at which each pair first joins) in @p merges.
/// @param data Observations (rows), the ones the tree was built from.
/// @param merges Merge history of those rows.
/// @return Pearson correlation over all pairs, or zero if either distance array has zero variance.
/// @throws std::invalid_argument As dendrogram_order(), or for fewer than 3 rows or a ragged matrix.
/// @par Example
/// @code
/// const std::vector<std::vector<double>> x{{0}, {1}, {10}};
/// std::println("{:.4f}", dm::stats::cophenetic_correlation(x, {{0, 1, 1.0, 2}, {2, 3, 9.5, 3}})); // 0.9948
/// @endcode
/// @par References
/// - R. R. Sokal and F. J. Rohlf (1962). The comparison of dendrograms by objective methods. Taxon 11, 33–40. doi:10.2307/1217208
/// @see plot_clustered_heatmap()
[[nodiscard]] double cophenetic_correlation(const std::vector<std::vector<double>>& data, const MergeHistory& merges);

/// @brief Builds the merge history of the rows of a matrix with agglomerative clustering on
///        Euclidean distance.
/// @param data Observations (rows), at least 2.
/// @param linkage Linkage criterion.
/// @return The merge history (rows − 1 merges).
/// @throws std::invalid_argument For fewer than 2 rows or ragged rows.
/// @par Example
/// @code
/// std::println("{}", dm::stats::merge_history({{0}, {1}, {10}}).size()); // 2
/// @endcode
/// @see AgglomerativeClustering
[[nodiscard]] MergeHistory merge_history(const std::vector<std::vector<double>>& data, LinkageCriterion linkage = LinkageCriterion::Average);

} // namespace datamunge::stats
