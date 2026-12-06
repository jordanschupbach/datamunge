/** @file tree_plots.h
 *  @brief Decision paths, rule summaries, and figures for fitted binary trees.
 */
#ifndef DATAMUNGE_STATS_TREE_PLOTS_H
#define DATAMUNGE_STATS_TREE_PLOTS_H

#include <datamunge/base/view.h>
#include <datamunge/plot/tree_diagram.h>
#include <datamunge/stats/tree_structure.h>

DATAMUNGE_C_BEGIN

/** @brief Borrows a fitted tree and its predictor and class labels.
 *  @par Example
 *  @code
 *  const datamunge_stats_BinaryTreeNode leaf = {.leaf = 1, .value = 3};
 *  const datamunge_stats_TreePlotView tree = {.nodes = &leaf, .count = 1};
 *  @endcode
 *  @see datamunge_stats_tree_decision_path */
typedef struct datamunge_stats_TreePlotView {
  const datamunge_stats_BinaryTreeNode* nodes; /**< Root-first nodes in fitted-tree order. */
  size_t count;                                /**< Number of nodes. */
  const datamunge_text* names;                 /**< Predictor names in split-feature order. */
  size_t feature_count;                        /**< Number of predictor names. */
  const datamunge_text* classes;               /**< Class labels, absent for a regression tree. */
  size_t class_count;                          /**< Number of class labels. */
} datamunge_stats_TreePlotView;

/** @brief Owns the traversed nodes and the corresponding split and merged rules.
 *  @par Example
 *  @code
 *  datamunge_stats_TreeDecisionPath path = {0};
 *  datamunge_stats_TreeDecisionPath_clear(&path);
 *  @endcode
 *  @see datamunge_stats_tree_decision_path */
typedef struct datamunge_stats_TreeDecisionPath {
  size_t* nodes;                /**< Node indices from root through the reached leaf. */
  datamunge_text* conditions;   /**< One owned condition per internal node. */
  size_t count;                 /**< Number of visited nodes. */
  size_t condition_count;       /**< Number of conditions. */
  size_t leaf;                  /**< Reached leaf index. */
  double prediction;            /**< Leaf value. */
  datamunge_text rule;         /**< Owned merged rule and prediction. */
} datamunge_stats_TreeDecisionPath;

/** @brief Frees path buffers and clears the result.
 *  @param path Owned or zero-initialized result, or NULL.
 *  @par Example
 *  @code
 *  datamunge_stats_TreeDecisionPath path = {0};
 *  datamunge_stats_TreeDecisionPath_clear(&path);
 *  @endcode
 *  @see datamunge_stats_tree_decision_path */
DATAMUNGE_C_API void datamunge_stats_TreeDecisionPath_clear(datamunge_stats_TreeDecisionPath* path);

/** @brief Follows the observation through the tree and combines repeated predictor tests.
 *  @param tree Fitted tree and labels.
 *  @param observation Feature values in tree feature order.
 *  @param out Empty destination for an owned path, zeroed on failure.
 *  @return DATAMUNGE_OK or a status describing malformed nodes, nonfinite inputs, or allocation failure.
 *  @par Example
 *  @code
 *  const datamunge_stats_BinaryTreeNode leaf = {.leaf = 1, .value = 3};
 *  const datamunge_stats_TreePlotView tree = {.nodes = &leaf, .count = 1};
 *  datamunge_stats_TreeDecisionPath path = {0};
 *  datamunge_stats_tree_decision_path(tree, datamunge_cvec_f64_of(NULL, 0), &path);
 *  datamunge_stats_TreeDecisionPath_clear(&path);
 *  @endcode
 *  @see datamunge_stats_tree_rules */
DATAMUNGE_C_API datamunge_status datamunge_stats_tree_decision_path(datamunge_stats_TreePlotView tree,
    datamunge_cvec_f64 observation, datamunge_stats_TreeDecisionPath* out);

/** @brief One leaf's merged rule and its fitted outcome.
 *  @par Example
 *  Read a rule from the owning datamunge_stats_TreeRules result.
 *  @see datamunge_stats_tree_rules */
typedef struct datamunge_stats_TreeRule {
  size_t leaf;                /**< Leaf index. */
  datamunge_text condition;  /**< Merged predictor bounds. */
  double prediction;         /**< Numeric leaf value or class index. */
  datamunge_text outcome;    /**< Formatted prediction or class label. */
  size_t samples;            /**< Number of training rows that reached the leaf. */
  double spread;             /**< Standard deviation for regression, purity for classification. */
} datamunge_stats_TreeRule;

/** @brief Owns the rules in left-first traversal order.
 *  @par Example
 *  @code
 *  datamunge_stats_TreeRules rules = {0};
 *  datamunge_stats_TreeRules_clear(&rules);
 *  @endcode
 *  @see datamunge_stats_tree_rules */
typedef struct datamunge_stats_TreeRules {
  datamunge_stats_TreeRule* rows; /**< Owned rules. */
  size_t count;                  /**< Number of rules. */
} datamunge_stats_TreeRules;

/** @brief Frees the rule list and clears the result.
 *  @param rules An owned or zero-initialized rule list, or NULL.
 *  @par Example
 *  @code
 *  datamunge_stats_TreeRules rules = {0};
 *  datamunge_stats_TreeRules_clear(&rules);
 *  @endcode
 *  @see datamunge_stats_tree_rules */
DATAMUNGE_C_API void datamunge_stats_TreeRules_clear(datamunge_stats_TreeRules* rules);

/** @brief Summarizes the conditions, outcomes and spread of each leaf in traversal order.
 *  @param tree Fitted tree and labels.
 *  @param out Empty destination for owned rules, zeroed on failure.
 *  @return DATAMUNGE_OK or a status describing malformed nodes, invalid outcomes or allocation failure.
 *  @par Example
 *  @code
 *  const datamunge_stats_BinaryTreeNode leaf = {.leaf = 1, .value = 3};
 *  const datamunge_stats_TreePlotView tree = {.nodes = &leaf, .count = 1};
 *  datamunge_stats_TreeRules rules = {0};
 *  datamunge_stats_tree_rules(tree, &rules);
 *  datamunge_stats_TreeRules_clear(&rules);
 *  @endcode
 *  @see datamunge_stats_tree_decision_path */
DATAMUNGE_C_API datamunge_status datamunge_stats_tree_rules(datamunge_stats_TreePlotView tree,
    datamunge_stats_TreeRules* out);

/** @brief Draws a sorted rule table into an editable plot.
 *  @param plot Destination plot builder.
 *  @param tree Fitted tree and labels.
 *  @param title Table title, empty for the default.
 *  @return DATAMUNGE_OK or a status from rule generation or figure creation.
 *  @par Example
 *  Pass an empty RPlot builder and the fitted tree used for datamunge_stats_tree_rules().
 *  @see datamunge_plot_table_figure */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_tree_rules(datamunge_plot_PlotBuilder* plot,
    datamunge_stats_TreePlotView tree, datamunge_text title);

/** @brief Draws a tree with the observation's decisions highlighted.
 *  @param tree Fitted tree and labels.
 *  @param observation Feature values in tree feature order.
 *  @param title Diagram title, empty for the default.
 *  @param out Receives an owned diagram, released with datamunge_plot_Diagram_free().
 *  @return DATAMUNGE_OK or a status from path construction or rendering.
 *  @par Example
 *  Pass the feature values used for datamunge_stats_tree_decision_path().
 *  @see datamunge_plot_tree_diagram */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_tree_path(datamunge_stats_TreePlotView tree,
    datamunge_cvec_f64 observation, datamunge_text title, datamunge_plot_Diagram** out);

/** @brief Draws split labels, sample counts, and leaf colors for a fitted tree.
 *  @param tree Fitted tree and labels.
 *  @param title Diagram title.
 *  @param value_name Text preceding each regression prediction.
 *  @param show_gain Whether to display split impurity as gain.
 *  @param max_nodes Maximum permitted node count, zero for no cap.
 *  @param out Receives an owned diagram, released with datamunge_plot_Diagram_free().
 *  @return DATAMUNGE_OK or a status from diagram construction.
 *  @par Example
 *  Set value_name to "predict" and max_nodes to 255 for the default presentation.
 *  @see datamunge_plot_tree_diagram */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_tree_nodes(datamunge_stats_TreePlotView tree,
    datamunge_text title, datamunge_text value_name, int show_gain, size_t max_nodes, datamunge_plot_Diagram** out);

/** @brief Creates the fitted three-node representation of an AdaBoost stump.
 *  @param feature Split predictor index.
 *  @param threshold Split threshold.
 *  @param polarity Whether observations on the left predict class one (positive) or class zero.
 *  @param out Caller storage for three nodes.
 *  @par Example
 *  @code
 *  datamunge_stats_BinaryTreeNode stump[3];
 *  datamunge_stats_stump_tree_nodes(0, .5, 1, stump);
 *  @endcode
 *  @see datamunge_stats_plot_tree_nodes */
DATAMUNGE_C_API void datamunge_stats_stump_tree_nodes(size_t feature, double threshold, int polarity,
    datamunge_stats_BinaryTreeNode out[3]);

/** @brief Parameters for a two-predictor slice of a fitted tree.
 *  @par Example
 *  @code
 *  const datamunge_stats_TreePartitionOptions options = {.x_feature = 0, .y_feature = 1};
 *  @endcode
 *  @see datamunge_stats_plot_tree_partition */
typedef struct datamunge_stats_TreePartitionOptions {
  size_t x_feature;        /**< Horizontal predictor index. */
  size_t y_feature;        /**< Vertical predictor index. */
  datamunge_cvec_f64 fixed; /**< Fixed values for splits on predictors outside the slice. */
  datamunge_text title;    /**< Plot title, empty for the default. */
  datamunge_text response_label; /**< Name of the regression value shown in the subtitle. */
} datamunge_stats_TreePartitionOptions;

/** @brief Draws reachable leaf rectangles and overlays observed data.
 *  @param plot Destination plot builder.
 *  @param tree Fitted tree and labels.
 *  @param x Observed values on the horizontal axis.
 *  @param y Observed values on the vertical axis.
 *  @param response Observed responses or class indices.
 *  @param options Slice and display options. NULL selects predictors zero and one, and default labels.
 *  @return DATAMUNGE_OK or a status describing invalid tree, slice, data, or plot.
 *  @par Example
 *  Pass the observations in the two plotted predictor columns and their class indices.
 *  @see datamunge_stats_plot_tree_steps */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_tree_partition(datamunge_plot_PlotBuilder* plot,
    datamunge_stats_TreePlotView tree, datamunge_cvec_f64 x, datamunge_cvec_f64 y, datamunge_cvec_f64 response,
    const datamunge_stats_TreePartitionOptions* options);

/** @brief Draws one or more fitted regression trees as step functions.
 *  @param plot Destination plot builder.
 *  @param trees Trees in legend order. Only the node arrays and node counts are used.
 *  @param count Number of trees.
 *  @param labels One label per tree.
 *  @param feature Predictor on the horizontal axis.
 *  @param x Horizontal observations.
 *  @param y Observed responses.
 *  @param fixed Fixed values for other predictors, indexed in feature order.
 *  @param x_label Horizontal axis label.
 *  @param y_label Vertical axis label.
 *  @return DATAMUNGE_OK or a status describing invalid tree, slice, data, or plot.
 *  @par Example
 *  Supply a one-element tree array to include the locations of up to three jumps in the subtitle.
 *  @see datamunge_stats_plot_tree_partition */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_tree_steps(datamunge_plot_PlotBuilder* plot,
    const datamunge_stats_TreePlotView* trees, size_t count, const datamunge_text* labels, size_t feature,
    datamunge_cvec_f64 x, datamunge_cvec_f64 y, datamunge_cvec_f64 fixed, datamunge_text x_label, datamunge_text y_label);

DATAMUNGE_C_END
#endif /* DATAMUNGE_STATS_TREE_PLOTS_H */
