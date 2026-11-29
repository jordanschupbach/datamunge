#pragma once

/// @file graph_charts.hpp
/// @brief Charts of trees, graphs, flows, sets and correlation structure: generic dendrograms,
///        network layouts, Sankey/alluvial diagrams, UpSet plots and correlation-matrix plots.

#include <datamunge/plot/heatmap.hpp>
#include <datamunge/plot/plot.hpp>

#include <array>
#include <cstddef>
#include <string>
#include <vector>

namespace datamunge::graphics {

/// @brief One agglomeration step: clusters @ref left and @ref right join at @ref height.
///
/// Ids follow SciPy's linkage convention (and AgglomerativeClustering::Merge): 0..n−1 are the
/// leaves and n + k is the cluster formed by step k.
/// @par Example
/// @code
/// dm::graphics::DendrogramMerge m{.left = 0, .right = 1, .height = 0.5};
/// std::println("{}", m.height); // 0.5
/// @endcode
struct DendrogramMerge {
  std::size_t left{0};   ///< First cluster id.
  std::size_t right{0};  ///< Second cluster id.
  double height{0};      ///< Merge height (distance).
};

/// @brief Average-linkage (UPGMA) agglomeration of a symmetric distance matrix, like R's
///        `hclust(method = "average")`.
/// @param distances Symmetric n × n matrix with a zero diagonal (n ≥ 1).
/// @return n − 1 merges in increasing height; ties merge the lowest ids first.
/// @throws std::invalid_argument If the matrix is not square.
/// @par Example
/// @code
/// const auto m = dm::graphics::average_linkage({{0, 1, 4}, {1, 0, 3}, {4, 3, 0}});
/// std::println("{} {}", m[0].height, m[1].height); // 1 3.5
/// @endcode
/// @par References
/// - R. R. Sokal and C. D. Michener (1958). "A Statistical Method for Evaluating Systematic
///   Relationships". University of Kansas Science Bulletin 38, 1409-1438.
std::vector<DendrogramMerge> average_linkage(const std::vector<std::vector<double>>& distances);

/// @brief Leaf order of a dendrogram (left subtree before right), as drawn by dendrogram().
/// @param merges n − 1 merges over n leaves.
/// @return Leaf ids from left to right.
/// @throws std::invalid_argument If the merges do not form one tree.
/// @par Example
/// @code
/// const auto o = dm::graphics::dendrogram_order({{.left = 1, .right = 2, .height = 1},
///                                                {.left = 0, .right = 3, .height = 2}});
/// std::println("{} {} {}", o[0], o[1], o[2]); // 0 1 2
/// @endcode
std::vector<std::size_t> dendrogram_order(const std::vector<DendrogramMerge>& merges);

/// @brief Cluster of every leaf when the tree is cut at @p height (R's `cutree(h =)`): merges
///        above the height are undone.
/// @param merges n − 1 merges over n leaves.
/// @param height Cut height.
/// @return Cluster number per leaf, numbered 0, 1, … in order of each cluster's smallest leaf id
///         (as R's `cutree()` numbers them by observation).
/// @throws std::invalid_argument If the merges do not form one tree.
/// @par Example
/// @code
/// const auto c = dm::graphics::cut_dendrogram({{.left = 0, .right = 1, .height = 1},
///                                              {.left = 2, .right = 3, .height = 5}}, 2.0);
/// std::println("{} {} {}", c[0], c[1], c[2]); // 0 0 1
/// @endcode
std::vector<std::size_t> cut_dendrogram(const std::vector<DendrogramMerge>& merges, double height);

/// @brief Options for dendrogram().
/// @par Example
/// @code
/// dm::graphics::DendrogramOptions o{.cut_height = 2.5, .horizontal = true};
/// std::println("{}", o.horizontal); // true
/// @endcode
struct DendrogramOptions {
  std::vector<std::string> labels;   ///< Leaf labels (by leaf id); empty numbers the leaves.
  double cut_height{std::numeric_limits<double>::quiet_NaN()}; ///< Draw a cut line and colour subtrees; NaN for none.
  bool horizontal{false};            ///< Leaves on the y axis, heights along x (root at the right).
  std::vector<RGBA> palette;         ///< Subtree colours below the cut; empty uses a default palette.
  RGBA color{55, 65, 81};            ///< Colour of branches above the cut (or all branches).
};

/// @brief Draws any merge tree as a dendrogram, independent of the clustering module (R's
///        `plot(hclust)`, SciPy's `dendrogram()`).
///
/// Leaves sit at positions 0, 1, … in dendrogram_order(); each merge is a ⊓-shaped link at its
/// height joining the midpoints of its children. With a cut height, subtrees that merge entirely
/// below the cut are coloured by their cluster and a dashed line marks the cut.
/// @param merges n − 1 merges over n leaves (n ≥ 2).
/// @param options Labels, cut, orientation and colours.
/// @return The plot.
/// @throws std::invalid_argument If the merges do not form one tree or labels do not match.
/// @par Example
/// @code
/// const auto p = dm::graphics::dendrogram(dm::graphics::average_linkage({{0, 1, 4}, {1, 0, 3}, {4, 3, 0}}),
///                                         {.labels = {"a", "b", "c"}});
/// std::println("{}", p.series().size()); // 1
/// @endcode
RPlot dendrogram(const std::vector<DendrogramMerge>& merges, const DendrogramOptions& options = {});

/// @brief Layout algorithm for network_layout().
enum class NetworkLayout {
  force,     ///< Fruchterman–Reingold spring embedding.
  circular,  ///< Nodes evenly spaced on a circle, in input order.
  layered,   ///< Longest-path layers for directed acyclic graphs, ordered by barycentres.
};

/// @brief Node positions for a weighted graph given by an adjacency matrix.
/// @param adjacency n × n matrix; entry (i, j) ≠ 0 is an edge i → j with that weight.
/// @param layout Layout algorithm.
/// @param seed Random seed for the force layout's starting positions.
/// @param iterations Force-layout iterations.
/// @return One {x, y} per node, inside [−1, 1]² (layered: x = layer index, y = order in layer).
/// @throws std::invalid_argument If the matrix is not square, or (layered) the graph has a cycle.
/// @par Example
/// @code
/// const auto p = dm::graphics::network_layout({{0, 1}, {1, 0}}, dm::graphics::NetworkLayout::circular);
/// std::println("{} {}", p[0][0], p[1][0]); // 1 -1
/// @endcode
/// @par References
/// - T. M. J. Fruchterman and E. M. Reingold (1991). "Graph Drawing by Force-directed Placement".
///   Software: Practice and Experience 21(11), 1129-1164. doi:10.1002/spe.4380211102
/// - K. Sugiyama, S. Tagawa and M. Toda (1981). "Methods for Visual Understanding of Hierarchical
///   System Structures". IEEE Trans. SMC 11(2), 109-125. doi:10.1109/TSMC.1981.4308636
std::vector<std::array<double, 2>> network_layout(const std::vector<std::vector<double>>& adjacency,
                                                  NetworkLayout layout = NetworkLayout::force, unsigned seed = 1,
                                                  std::size_t iterations = 300);

/// @brief Options for network_plot().
/// @par Example
/// @code
/// dm::graphics::NetworkOptions o{.layout = dm::graphics::NetworkLayout::circular, .directed = true};
/// std::println("{}", o.directed); // true
/// @endcode
struct NetworkOptions {
  std::vector<std::string> labels;   ///< Node labels; empty numbers the nodes.
  NetworkLayout layout{NetworkLayout::force}; ///< Layout algorithm.
  bool directed{false};              ///< Draw arrows (and use both triangles of the matrix).
  double max_edge_width{5.0};        ///< Width of the strongest edge in pixels.
  bool signed_colors{true};          ///< Colour positive edges blue and negative red.
  std::vector<RGBA> node_colors;     ///< Optional per-node fill.
  unsigned seed{1};                  ///< Force-layout seed.
};

/// @brief Draws a weighted graph from its adjacency matrix: nodes as labelled points, edges as
///        segments whose width is proportional to |weight| and whose colour shows its sign.
/// @param adjacency n × n weights (undirected graphs use the upper triangle).
/// @param options Labels, layout, direction and styling.
/// @return The plot (axes hidden).
/// @throws std::invalid_argument As network_layout(), or if labels or colours do not match.
/// @par Example
/// @code
/// const auto p = dm::graphics::network_plot({{0, 0.5, 0}, {0.5, 0, -1}, {0, -1, 0}});
/// std::println("{}", p.axes_hidden()); // true
/// @endcode
RPlot network_plot(const std::vector<std::vector<double>>& adjacency, const NetworkOptions& options = {});

/// @brief One flow between consecutive stages of a Sankey diagram.
/// @par Example
/// @code
/// dm::graphics::SankeyFlow f{.stage = 0, .from = 1, .to = 0, .value = 12};
/// std::println("{}", f.value); // 12
/// @endcode
struct SankeyFlow {
  std::size_t stage{0};  ///< Source stage; the target is stage + 1.
  std::size_t from{0};   ///< Node index within the source stage.
  std::size_t to{0};     ///< Node index within the target stage.
  double value{0};       ///< Flow size (nonnegative).
  std::size_t group{SIZE_MAX}; ///< Colour index into the palette; SIZE_MAX uses the source node's.
};

/// @brief Draws flows between ordered categorical stages (a Sankey or alluvial diagram, like
///        ggalluvial). Node heights are the larger of total inflow and outflow; nodes stack with
///        gaps in each stage column, and each flow is a band of constant width that follows a
///        smooth S-curve.
/// @param stage_nodes Node names per stage (at least 2 stages).
/// @param flows Flows between consecutive stages.
/// @param palette Node colours by node index within a stage, cycled; a flow takes the colour of
///        its group when set, else of its source node. When any flow has a group, nodes after the
///        first stage are drawn grey so that only the groups carry colour.
/// @return The plot (axes hidden).
/// @throws std::invalid_argument If a flow refers to a missing stage or node, or is negative.
/// @par Example
/// @code
/// const auto p = dm::graphics::sankey({{"a", "b"}, {"x", "y"}},
///                                     {{.stage = 0, .from = 0, .to = 1, .value = 3}});
/// std::println("{}", p.axes_hidden()); // true
/// @endcode
/// @par References
/// - M. Rosvall and C. T. Bergstrom (2010). "Mapping Change in Large Networks". PLoS ONE 5(1),
///   e8694. doi:10.1371/journal.pone.0008694
RPlot sankey(const std::vector<std::vector<std::string>>& stage_nodes, const std::vector<SankeyFlow>& flows,
             const std::vector<RGBA>& palette = {});

/// @brief Builds an alluvial diagram from per-item labels at several stages (for example cluster
///        assignments from successive runs, or true against predicted classes): each item flows
///        from its label at stage s to its label at stage s + 1, and every band keeps the colour
///        of its items' first-stage label.
/// @param assignments One label vector per stage, all the same length.
/// @param stage_titles Optional heading per stage.
/// @return The plot.
/// @throws std::invalid_argument If fewer than two stages are given or their lengths differ.
/// @par Example
/// @code
/// const auto p = dm::graphics::alluvial({{"a", "a", "b"}, {"x", "y", "y"}});
/// std::println("{}", p.axes_hidden()); // true
/// @endcode
RPlot alluvial(const std::vector<std::vector<std::string>>& assignments, const std::vector<std::string>& stage_titles = {});

/// @brief One exclusive intersection of an UpSet plot: the items whose membership pattern is
///        exactly @ref members.
/// @par Example
/// See upset_intersections().
struct UpsetIntersection {
  std::vector<bool> members;  ///< Membership pattern, one flag per set.
  std::size_t count{0};       ///< Number of items with this exact pattern.
};

/// @brief Exclusive set intersections of a membership table, largest first (ties keep the
///        order of first appearance); items in no set are omitted.
/// @param membership Rows are items, columns sets.
/// @return The nonempty intersections.
/// @throws std::invalid_argument If rows differ in length.
/// @par Example
/// @code
/// const auto i = dm::graphics::upset_intersections({{true, false}, {true, true}, {true, false}});
/// std::println("{} {}", i.size(), i[0].count); // 2 2
/// @endcode
std::vector<UpsetIntersection> upset_intersections(const std::vector<std::vector<bool>>& membership);

/// @brief Draws an UpSet plot: bars of exclusive intersection sizes above a dot matrix that shows
///        which sets form each intersection, with set sizes as bars on the left.
/// @param membership Rows are items, columns sets.
/// @param set_names One name per set.
/// @param max_intersections Show at most this many intersections (0 for all).
/// @return The plot (axes hidden; values written on the bars).
/// @throws std::invalid_argument If names do not match the columns.
/// @par Example
/// @code
/// const auto p = dm::graphics::upset_plot({{true, false}, {true, true}}, {"A", "B"});
/// std::println("{}", p.axes_hidden()); // true
/// @endcode
/// @par References
/// - A. Lex, N. Gehlenborg, H. Strobelt, R. Vuillemot and H. Pfister (2014). "UpSet:
///   Visualization of Intersecting Sets". IEEE TVCG 20(12), 1983-1992. doi:10.1109/TVCG.2014.2346248
RPlot upset_plot(const std::vector<std::vector<bool>>& membership, const std::vector<std::string>& set_names,
                 std::size_t max_intersections = 0);

/// @brief Glyph used by correlation_plot().
enum class CorrelationGlyph {
  square,   ///< Filled square whose area is |r|.
  circle,   ///< Filled circle whose area is |r|.
  ellipse,  ///< Ellipse whose eccentricity and tilt follow r (Murdoch–Chow).
  number,   ///< The coefficient written in a coloured cell.
};

/// @brief Options for correlation_plot().
/// @par Example
/// @code
/// dm::graphics::CorrelationPlotOptions o{.glyph = dm::graphics::CorrelationGlyph::ellipse, .cluster = true};
/// std::println("{}", o.cluster); // true
/// @endcode
struct CorrelationPlotOptions {
  CorrelationGlyph glyph{CorrelationGlyph::circle}; ///< Glyph per cell.
  bool cluster{false};               ///< Reorder by average-linkage clustering on 1 − r.
  std::vector<std::vector<double>> p_values; ///< Optional p-values; cells with p > alpha get a cross.
  double alpha{0.05};                ///< Significance level for p_values.
  bool lower_only{false};            ///< Draw only the lower triangle and the diagonal.
  bool color_bar{true};              ///< Add a colour bar for r.
};

/// @brief Order used by correlation_plot(): input order, or the leaf order of average-linkage
///        clustering on the dissimilarity 1 − r.
/// @param r Correlation matrix.
/// @param cluster Whether to cluster.
/// @return Variable index at each display position.
/// @par Example
/// @code
/// const auto o = dm::graphics::correlation_order({{1, 0, 0.9}, {0, 1, 0}, {0.9, 0, 1}}, true);
/// std::println("{} {} {}", o[0], o[1], o[2]); // 1 0 2
/// @endcode
std::vector<std::size_t> correlation_order(const std::vector<std::vector<double>>& r, bool cluster);

/// @brief Draws a correlation matrix with circles, squares, ellipses or numbers on a diverging
///        scale from −1 to 1, optionally clustered and with non-significant cells crossed out
///        (R's corrplot).
/// @param r Symmetric correlation matrix.
/// @param labels One label per variable.
/// @param options Glyph, ordering, significance and layout.
/// @return The plot.
/// @throws std::invalid_argument If shapes do not match.
/// @par Example
/// @code
/// const auto p = dm::graphics::correlation_plot({{1, 0.5}, {0.5, 1}}, {"a", "b"}, {.color_bar = false});
/// std::println("{}", p.series().size()); // 5
/// @endcode
/// @par References
/// - D. J. Murdoch and E. D. Chow (1996). "A Graphical Display of Large Correlation Matrices".
///   The American Statistician 50(2), 178-180. doi:10.1080/00031305.1996.10474371
/// - M. Friendly (2002). "Corrgrams: Exploratory Displays for Correlation Matrices". The American
///   Statistician 56(4), 316-324. doi:10.1198/000313002533
/// - T. Wei and V. Simko. R package corrplot: https://github.com/taiyun/corrplot
RPlot correlation_plot(const std::vector<std::vector<double>>& r, const std::vector<std::string>& labels,
                       const CorrelationPlotOptions& options = {});

} // namespace datamunge::graphics
