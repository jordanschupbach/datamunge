/** @file association_rule_plots.h
 *  @brief Native scatter, grouped matrix, and graph of scored association rules.
 *
 * C++: datamunge/algorithms/association_rule_plots.hpp. */
#ifndef DATAMUNGE_ALGORITHMS_ASSOCIATION_RULE_PLOTS_H
#define DATAMUNGE_ALGORITHMS_ASSOCIATION_RULE_PLOTS_H

#include <datamunge/algorithms/association_rules.h>
#include <datamunge/plot/diagram.h>
#include <datamunge/plot/plot.h>

DATAMUNGE_C_BEGIN

/** @brief Borrowed rules and the dictionary used for item names. */
typedef struct datamunge_algorithms_RulePlotInput {
  const datamunge_algorithms_AssociationRule* rules; /**< Nonempty rule array in input order. */
  size_t                                      rule_count;  /**< Number of rules. */
  const datamunge_text*                       labels;      /**< Item names indexed by item id. */
  size_t                                      label_count; /**< Number of item names. */
} datamunge_algorithms_RulePlotInput;

/** @brief Draw support versus confidence, colored by lift, with the highest-lift rules numbered.
 *  Missing lift ranks after numeric lifts. The color scale supplies its missing color.
 *  @param plot Plot builder receiving the layers, labels and color bar.
 *  @param input Borrowed rules and names.
 *  @param transactions Positive transaction count, used to normalize support.
 *  @param label_top Number to annotate (zero omits annotations). Ties use input order.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR, DATAMUNGE_NO_MEMORY,
 *          or a builder error. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_plot_rule_scatter(
    datamunge_plot_PlotBuilder*        plot,
    datamunge_algorithms_RulePlotInput input,
    size_t                             transactions,
    size_t                             label_top);

/** @brief Draw the grouped rule matrix, colored by maximum lift and annotated with rule counts.
 *  @param plot Plot builder receiving the heatmap and labels.
 *  @param input Borrowed rules and names.
 *  @param max_items Positive limit on antecedent columns. Frequency ties use item id order.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR, DATAMUNGE_NO_MEMORY,
 *          or a builder error. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_plot_rule_matrix(
    datamunge_plot_PlotBuilder*        plot,
    datamunge_algorithms_RulePlotInput input,
    size_t                             max_items);

/** @brief Draw antecedents, selected rules and consequents, with rule size based on support.
 *  Missing lift ranks after numeric lifts.
 *  @param input Borrowed rules and names.
 *  @param max_rules Positive limit on displayed rules, selected by lift then input order.
 *  @param out Receives a new diagram. Release it with datamunge_plot_Diagram_free().
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT, DATAMUNGE_LENGTH_ERROR, DATAMUNGE_NO_MEMORY,
 *          or a diagram error. */
DATAMUNGE_C_API datamunge_status datamunge_algorithms_rule_graph(
    datamunge_algorithms_RulePlotInput input,
    size_t                             max_rules,
    datamunge_plot_Diagram**           out);

DATAMUNGE_C_END
#endif
