/** @file tree_diagram.h
 *  @brief Laid-out rooted-tree diagrams (decision trees): question/prediction boxes, branch
 *         labels and optional stacked composition bars, drawn as a datamunge_plot_Diagram.
 *
 *  C++: datamunge/plot/tree_diagram.hpp (`graphics::TreeDiagramNode`, `TreeDiagramOptions`,
 *  `tree_diagram()`, `tree_diagram_number()`, `tree_diagram_palette()`).
 */
#ifndef DATAMUNGE_PLOT_TREE_DIAGRAM_H
#define DATAMUNGE_PLOT_TREE_DIAGRAM_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/plot/diagram.h>
#include <datamunge/plot/plot.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief One node of a tree diagram (C++ `TreeDiagramNode`); arrays are borrowed. */
typedef struct datamunge_plot_TreeDiagramNode {
  datamunge_text heading;               /**< First line: the question (split) or the prediction (leaf). */
  datamunge_text detail;                /**< Further lines (may contain newlines); empty for none. */
  const size_t* children;               /**< Child node indices, drawn left to right. */
  size_t n_children;                    /**< Number of children. */
  const datamunge_text* branch_labels;  /**< Label on the branch to each child (none, or one per child). */
  size_t n_branch_labels;               /**< Number of branch labels. */
  const double* shares;                 /**< Optional nonnegative composition drawn as a stacked bar. */
  size_t n_shares;                      /**< Number of shares. */
  datamunge_plot_RGB fill;              /**< Box fill. */
  datamunge_plot_RGB border;            /**< Box border. */
} datamunge_plot_TreeDiagramNode;

/** @brief A node with the C++ defaults: empty texts and arrays, fill (241, 245, 249), border
 *         (71, 85, 105). */
#define DATAMUNGE_PLOT_TREE_DIAGRAM_NODE_INIT \
  {{"", 0}, {"", 0}, NULL, 0, NULL, 0, NULL, 0, {241, 245, 249, 1.0}, {71, 85, 105, 1.0}}

/** @brief Options of datamunge_plot_tree_diagram() (C++ `TreeDiagramOptions`); arrays are borrowed. */
typedef struct datamunge_plot_TreeDiagramOptions {
  datamunge_text title;              /**< Title above the tree; empty for none. */
  datamunge_text subtitle;           /**< Smaller line under the title; empty for none. */
  const datamunge_text* legend;      /**< Names of the share components; a key is drawn when nonempty. */
  size_t n_legend;                   /**< Number of legend names. */
  const datamunge_plot_RGB* palette; /**< Share colours, cycled; none uses the class palette. */
  size_t n_palette;                  /**< Number of palette colours. */
  double font_size;                  /**< Node text size in pixels before scaling to max_width. */
  double node_width;                 /**< Minimum box width in diagram units (60 pixels each). */
  double max_width;                  /**< Output width cap in pixels. */
  size_t max_nodes;                  /**< Refuse larger trees (0 means no limit). */
} datamunge_plot_TreeDiagramOptions;

/** @brief Defaults: no title, subtitle or legend, class palette, 19 px, 3 units, 1100 px, 255 nodes.
 *  @return The options. */
DATAMUNGE_C_API datamunge_plot_TreeDiagramOptions datamunge_plot_TreeDiagramOptions_default(void);

/** @brief The default share palette (the class palette, datamunge_plot_class_palette()).
 *  @param out Receives a pointer to the static table.
 *  @return The number of colours (6). */
DATAMUNGE_C_API size_t datamunge_plot_tree_diagram_palette(const datamunge_plot_RGB** out);

/** @brief Compact text for a threshold or prediction: the shortest round-trip decimal when it has
 *         at most @p significant significant digits ("-0" becomes "0"), otherwise `%.<significant>g`.
 *  @param value Finite number.
 *  @param significant Significant digits kept when rounding (at least 1; C++ default 4).
 *  @param out Receives the NUL-terminated text, released with datamunge_free().
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("tree_diagram_number: value must be finite",
 *          "tree_diagram_number: need at least one significant digit"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_plot_tree_diagram_number(double value, int significant, char** out);

/** @brief Draws a rooted tree with a tidy top-down layout (tree_diagram()).
 *
 *  Node 0 is the root. Leaves take consecutive slots in depth-first order and every internal
 *  node is centred over its children. Boxes are sized to their text; a node with shares gets a
 *  stacked bar along its bottom line; branch labels sit on the branches on a white backing.
 *  @param nodes The nodes; every node except the root is the child of exactly one node.
 *  @param n Number of nodes.
 *  @param options Options (NULL for the defaults).
 *  @param out Receives the new diagram.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("tree_diagram: no nodes", "tree_diagram: sizes
 *          must be finite and positive", "tree_diagram: branch_labels must be empty or one per
 *          child", "tree_diagram: children must be distinct non-root nodes", "tree_diagram: every
 *          node must be reachable from node 0", "tree_diagram: shares must be finite and
 *          nonnegative", Diagram errors); DATAMUNGE_LENGTH_ERROR ("tree_diagram: more nodes than
 *          max_nodes"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_plot_tree_diagram(const datamunge_plot_TreeDiagramNode* nodes, size_t n,
                                                            const datamunge_plot_TreeDiagramOptions* options,
                                                            datamunge_plot_Diagram** out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_PLOT_TREE_DIAGRAM_H */
