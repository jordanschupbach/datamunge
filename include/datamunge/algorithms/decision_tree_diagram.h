/** @file decision_tree_diagram.h
 *  @brief Draws fitted ID3 and C4.5-style decision trees (C++: decision_tree_diagram.hpp). */
#ifndef DATAMUNGE_ALGORITHMS_DECISION_TREE_DIAGRAM_H
#define DATAMUNGE_ALGORITHMS_DECISION_TREE_DIAGRAM_H

#include <datamunge/algorithms/decision_tree_induction.h>
#include <datamunge/base/view.h>
#include <datamunge/plot/tree_diagram.h>

DATAMUNGE_C_BEGIN

/** @brief A borrowed list of names. Individual names may be empty. */
typedef struct datamunge_algorithms_TreeDiagramNames {
  const datamunge_text* names; /**< Array of length count. */
  size_t                count; /**< Number of names. */
} datamunge_algorithms_TreeDiagramNames;

/** @brief Borrowed names and optional training observations for a decision-tree diagram. */
typedef struct datamunge_algorithms_DecisionTreeDiagramOptions {
  datamunge_algorithms_TreeDiagramNames feature_names; /**< Feature names; empty uses x0, x1, ... */
  datamunge_algorithms_TreeDiagramNames
      class_names; /**< Names indexed by nonnegative class label. */
  const datamunge_algorithms_TreeDiagramNames* value_names; /**< Category names per ID3 feature. */
  size_t                    value_name_count; /**< Number of feature entries in value_names. */
  const datamunge_cvec_f64* rows;             /**< Optional borrowed strided feature rows. */
  size_t                    row_count;        /**< Number of feature rows. */
  const int*                labels;           /**< Class label of each training row. */
  size_t                    label_count;      /**< Must equal row_count. */
  datamunge_text            title;            /**< Title; empty omits it. */
  size_t                    max_nodes;        /**< Complete node cap; zero disables. */
} datamunge_algorithms_DecisionTreeDiagramOptions;

/** @brief Draws every split and leaf of a fitted tree, with optional routed class counts and
 * entropy.
 *
 * ID3 category numbers are truncated toward zero. Missing or nonrepresentable categories stop
 * at the current node. A C4.5 branch tests the feature against the fitted threshold.
 * @param tree Borrowed root-first tree, with ID3 branches in increasing category order.
 * @param options Borrowed names and data. NULL uses no names or rows, with a 255-node cap.
 * @param out Receives the owned diagram on success. Release with datamunge_plot_Diagram_free().
 * @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for malformed input, DATAMUNGE_LENGTH_ERROR
 *         for the node or storage limits, DATAMUNGE_NO_MEMORY, or an error from the layout. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_plot_decision_tree(
    const datamunge_algorithms_DecisionTree*               tree,
    const datamunge_algorithms_DecisionTreeDiagramOptions* options,
    datamunge_plot_Diagram**                               out);

DATAMUNGE_C_END
#endif
