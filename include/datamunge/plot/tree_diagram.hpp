#pragma once

/// @file tree_diagram.hpp
/// @brief Laid-out rooted-tree diagrams for fitted decision trees. Each internal node asks a
/// question, each branch carries the answer that leads to it, and each leaf shows its prediction,
/// optionally with a stacked bar of the class mix (or any other composition) at every node.

#include <datamunge/plot/class_regions.hpp>
#include <datamunge/plot/diagram.hpp>

#include <cstddef>
#include <string>
#include <vector>

namespace datamunge::graphics {

/// @brief One node of a tree_diagram(): text, children and an optional composition bar.
/// @par Example
/// @code
/// dm::graphics::TreeDiagramNode root{.heading = "x", .children = {1, 2},
///                                    .branch_labels = {"≤ 3.5", "> 3.5"}};
/// std::println("{}", root.children.size()); // 2
/// @endcode
struct TreeDiagramNode {
  std::string              heading;       ///< First line: the question (split) or the prediction (leaf).
  std::string              detail;        ///< Further lines (may contain newlines); empty for none.
  std::vector<std::size_t> children;      ///< Child node indices, drawn left to right.
  std::vector<std::string> branch_labels; ///< Label on the branch to each child; empty or one per child.
  std::vector<double>      shares;        ///< Optional nonnegative composition drawn as a stacked bar.
  RGB                      fill{241, 245, 249};  ///< Box fill.
  RGB                      border{71, 85, 105};  ///< Box border.
};

/// @brief Options for tree_diagram().
/// @par Example
/// @code
/// dm::graphics::TreeDiagramOptions o{.title = "Iris tree", .legend = {"setosa", "versicolor"}};
/// std::println("{}", o.legend.size()); // 2
/// @endcode
struct TreeDiagramOptions {
  std::string              title;          ///< Title above the tree; empty for none.
  std::string              subtitle;       ///< Smaller line under the title; empty for none.
  std::vector<std::string> legend;         ///< Names of the share components; a key is drawn when nonempty.
  std::vector<RGB>         palette;        ///< Share colours, cycled; empty uses tree_diagram_palette().
  double                   font_size{19};  ///< Node text size in pixels before scaling to max_width.
  double                   node_width{3.0}; ///< Minimum box width in diagram units (60 pixels each).
  double                   max_width{1100}; ///< Output width cap in pixels; wider trees are scaled down.
  std::size_t              max_nodes{255};  ///< Refuse larger trees (0 means no limit).
};

/// @brief The default categorical palette used for shares and class-coloured leaves.
/// @return Six colours that stay distinguishable when tinted.
/// @par Example
/// @code
/// std::println("{}", dm::graphics::tree_diagram_palette().size()); // 6
/// @endcode
const std::vector<RGB>& tree_diagram_palette();

/// @brief Compact text for a split threshold or prediction: the shortest exact decimal when it
/// has at most `significant` significant digits, otherwise rounded to that many.
/// @param value Finite number.
/// @param significant Significant digits kept when rounding (at least 1).
/// @return Text such as "2.45", "1.529" or "1.235e+05".
/// @par Example
/// @code
/// std::println("{} {}", dm::graphics::tree_diagram_number(2.45),
///              dm::graphics::tree_diagram_number(1.529433)); // 2.45 1.529
/// @endcode
std::string tree_diagram_number(double value, int significant = 4);

/// @brief Draw a rooted tree with a tidy top-down layout.
///
/// Node 0 is the root. Leaves take consecutive slots in depth-first order and every internal
/// node is centred over its children, so branches never cross. Boxes are sized to their text, a
/// node with shares gets a stacked bar along its bottom line, and branch labels sit on the
/// branches with a white backing.
/// @param nodes The nodes; every node except the root must be the child of exactly one node.
/// @param options Title, legend, palette and sizes.
/// @return The diagram.
/// @throws std::invalid_argument If nodes is empty, children are out of range or repeated, a node
/// is unreachable, branch labels do not match children, or shares are negative or nonfinite.
/// @throws std::length_error If max_nodes is nonzero and smaller than the number of nodes.
/// @par Example
/// @code
/// std::vector<dm::graphics::TreeDiagramNode> t(3);
/// t[0] = {.heading = "x", .detail = "n = 6", .children = {1, 2},
///         .branch_labels = {"≤ 3.5", "> 3.5"}, .shares = {3, 3}};
/// t[1] = {.heading = "A", .detail = "n = 3", .shares = {3, 0}};
/// t[2] = {.heading = "B", .detail = "n = 3", .shares = {0, 3}};
/// const auto svg = dm::graphics::tree_diagram(t, {.legend = {"A", "B"}}).to_svg();
/// std::println("{}", svg.find("3.5") != std::string::npos); // true
/// @endcode
Diagram tree_diagram(const std::vector<TreeDiagramNode>& nodes, const TreeDiagramOptions& options = {});

} // namespace datamunge::graphics
