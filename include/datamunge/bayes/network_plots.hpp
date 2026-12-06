#pragma once
/// @file network_plots.hpp
/// @brief Figures for discrete Bayesian networks: the graph with each node's conditional
/// probability table, and marginal distributions before and after evidence or intervention.

#include <datamunge/bayes/discrete_network.hpp>
#include <datamunge/plot/diagram.hpp>
#include <datamunge/plot/plot.hpp>

#include <string>
#include <vector>

namespace datamunge::bayes {

/// @brief Draws a discrete Bayesian network with its conditional probability tables.
///
/// Each node is a box holding its name, a header P(=s) naming the state columns, and its table:
/// for a root node the probability of each state, and for a node with parents one row per parent configuration, written as the parents'
/// states followed by the child's state probabilities. Rows follow the network's mixed-radix order
/// (parents in increasing node order, the last parent varying fastest). Arrows run from parent to
/// child.
/// @param network The network.
/// @param positions One diagram coordinate per node (x right, y up).
/// @param names One name per node.
/// @param state_names Per node, one name per state (empty: states 0, 1, ...).
/// @param digits Decimal places of the probabilities, from 0 to 6 (default 2).
/// @return The diagram.
/// @throws std::invalid_argument If the labels, precision or diagram geometry are invalid.
/// @throws std::length_error If the network is too large to lay out.
/// @par Example
/// @code
/// const dm::causal::DAG g(2, {{0, 1}});
/// const dm::bayes::DiscreteBayesianNetwork net(g, {2, 2}, {{0.7, 0.3}, {0.9, 0.1, 0.4, 0.6}});
/// const auto d = dm::bayes::network_diagram(net, {{0, 0}, {6, 0}}, {"Rain", "Wet"});
/// std::println("{}", d.to_svg().find("0.60") != std::string::npos); // true
/// @endcode
/// @par References
/// - J. Pearl (1988). *Probabilistic Reasoning in Intelligent Systems*. Morgan Kaufmann.
/// - D. Koller and N. Friedman (2009). *Probabilistic Graphical Models: Principles and
///   Techniques*. MIT Press, chapter 3.
/// @see plot_network_marginals(), causal::DAG::diagram()
[[nodiscard]] graphics::Diagram network_diagram(const DiscreteBayesianNetwork& network,
                                                const std::vector<graphics::DiagramPoint>& positions,
                                                const std::vector<std::string>& names,
                                                const std::vector<std::vector<std::string>>& state_names = {},
                                                int digits = 2);

/// @brief Marginal distribution of every node before (grey) and after (blue) evidence or an
/// intervention, as horizontal bars.
///
/// The subtitle names the observed and set nodes; their updated
/// distributions put all mass on the given state. The difference between conditioning on a node
/// (evidence) and setting it (intervention) shows in its ancestors: evidence changes them,
/// an intervention does not.
/// @param network The network.
/// @param names One name per node.
/// @param evidence Observed (node, state) pairs.
/// @param intervention Set (node, state) pairs.
/// @param state_names Per node, one name per state (empty: states 0, 1, ...).
/// @return The plot, one row per node state, the first node at the top.
/// @throws std::invalid_argument If the names do not match, or the assignments are invalid
///         (see DiscreteBayesianNetwork::marginal()).
/// @throws std::domain_error If evidence has zero probability or contradicts an intervention.
/// @throws std::length_error If a marginal exceeds the enumeration budget, or the plot is too large.
/// @par Example
/// @code
/// const dm::causal::DAG g(2, {{0, 1}});
/// const dm::bayes::DiscreteBayesianNetwork net(g, {2, 2}, {{0.7, 0.3}, {0.9, 0.1, 0.4, 0.6}});
/// const auto p = dm::bayes::plot_network_marginals(net, {"Rain", "Wet"}, {{1, 1}});
/// std::println("{}", p.subtitle_text()); // grey: no evidence; blue: given Wet = 1
/// @endcode
/// @par References
/// - D. Koller and N. Friedman (2009). *Probabilistic Graphical Models: Principles and
///   Techniques*. MIT Press, chapters 9 and 21.
/// @see network_diagram(), DiscreteBayesianNetwork::marginal()
[[nodiscard]] graphics::RPlot plot_network_marginals(const DiscreteBayesianNetwork& network,
                                                     const std::vector<std::string>& names,
                                                     const DiscreteAssignments& evidence = {},
                                                     const DiscreteAssignments& intervention = {},
                                                     const std::vector<std::vector<std::string>>& state_names = {});

} // namespace datamunge::bayes
