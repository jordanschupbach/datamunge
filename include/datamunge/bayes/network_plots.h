/** @file network_plots.h
 *  @brief Conditional-table diagrams and marginal comparison plots.
 *
 *  C++: datamunge/bayes/network_plots.hpp.
 */
#ifndef DATAMUNGE_BAYES_NETWORK_PLOTS_H
#define DATAMUNGE_BAYES_NETWORK_PLOTS_H

#include <datamunge/bayes/discrete_network.h>
#include <datamunge/plot/plot.h>

DATAMUNGE_C_BEGIN

/** @brief Optional labels for every state of one node, in state order. */
typedef struct datamunge_bayes_StateNames {
  const datamunge_text* names; /**< Borrowed names, one per state. */
  size_t count;                /**< Number of state names. */
} datamunge_bayes_StateNames;

/** @brief Draws the graph with the conditional probability table inside each node box.
 *
 *  The last parent axis varies fastest. Root boxes have a green fill.
 *  @param network Network to draw, or NULL for an empty network.
 *  @param positions Node centers in diagram units, x right and y up.
 *  @param position_count Number of positions, equal to the number of nodes.
 *  @param names Node names in node order.
 *  @param name_count Number of names, equal to the number of nodes.
 *  @param state_names One list per node, or NULL when @p state_name_count is zero.
 *  @param state_name_count Number of label lists. Zero uses numeric state indices.
 *  @param digits Number of decimal places, from 0 to 6 inclusive.
 *  @param out Receives the diagram on success, released with datamunge_plot_Diagram_free().
 *             Unchanged on failure. All input views are borrowed for the call.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for invalid labels, precision or geometry,
 *          DATAMUNGE_LENGTH_ERROR for oversized scratch storage, or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  On the one-node network from datamunge_bayes_DiscreteBayesianNetwork_create(), use position
 *  {0, 0}, name "Rain", zero label lists and digits 2 to display the probabilities as 0.30 and 0.70.
 *  @par References
 *  - J. Pearl (1988). Probabilistic Reasoning in Intelligent Systems. Morgan Kaufmann.
 *  @see datamunge_bayes_plot_network_marginals()
 */
DATAMUNGE_C_API datamunge_status datamunge_bayes_network_diagram(
    const datamunge_bayes_DiscreteBayesianNetwork* network, const datamunge_plot_DiagramPoint* positions,
    size_t position_count, const datamunge_text* names, size_t name_count,
    const datamunge_bayes_StateNames* state_names, size_t state_name_count, int digits, datamunge_plot_Diagram** out);

/** @brief Draws prior marginal probabilities in gray and conditioned or intervened values in blue.
 *
 *  Bars are grouped by node, with the first node and its first state at the top. Each
 *  marginal uses an enumeration budget of 1,000,000 assignments after ancestor pruning.
 *  @param plot Destination plot builder. A builder error can leave partial output.
 *  @param network Network to summarize.
 *  @param names Node names in node order.
 *  @param name_count Number of names, equal to the number of nodes.
 *  @param evidence Optional observed (node, state) assignments.
 *  @param evidence_count Number of observations. Zero permits NULL evidence.
 *  @param intervention Optional fixed states that replace the assigned mechanisms.
 *  @param intervention_count Number of interventions. Zero permits NULL intervention.
 *  @param state_names One list per node, or NULL when @p state_name_count is zero.
 *  @param state_name_count Number of label lists. Zero uses numeric state indices.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT for an empty network, mismatched labels or
 *          invalid assignments, DATAMUNGE_DOMAIN_ERROR for impossible or contradictory evidence,
 *          DATAMUNGE_LENGTH_ERROR for exceeded enumeration or storage limits, or DATAMUNGE_NO_MEMORY.
 *  @par Example
 *  For the network in datamunge_bayes_network_diagram(), pass one evidence assignment {0, 1}
 *  and no intervention. The blue bars put all mass on state 1, with subtitle
 *  "grey: no evidence; blue: given Rain = 1".
 *  @par References
 *  - D. Koller and N. Friedman (2009). Probabilistic Graphical Models. MIT Press, chapters 9 and 21.
 *  @see datamunge_bayes_DiscreteBayesianNetwork_marginal()
 */
DATAMUNGE_C_API datamunge_status datamunge_bayes_plot_network_marginals(datamunge_plot_PlotBuilder* plot,
    const datamunge_bayes_DiscreteBayesianNetwork* network, const datamunge_text* names, size_t name_count,
    const datamunge_bayes_DiscreteAssignment* evidence, size_t evidence_count,
    const datamunge_bayes_DiscreteAssignment* intervention, size_t intervention_count,
    const datamunge_bayes_StateNames* state_names, size_t state_name_count);

DATAMUNGE_C_END
#endif
