#pragma once
/// @file association_rule_plots.hpp
/// @brief Association-rule graphics after Hahsler and Chelluboina (arulesViz): support against
///        confidence coloured by lift, a grouped consequent × antecedent-item matrix, and an
///        item → rule → item graph.

#include <datamunge/algorithms/association_rules.hpp>
#include <datamunge/plot/diagram.hpp>
#include <datamunge/plot/plot.hpp>

#include <cstddef>
#include <string>
#include <vector>

namespace datamunge::algorithms {

/// @brief Scatter of rule support (share of transactions) against confidence, coloured by lift
///        with a colour bar; the @p label_top highest-lift rules are numbered on the plot and
///        listed in a footnote-style legend.
///
/// Subtitle: "R rules; lift a to b; highest: LHS => RHS (L)".
/// @param rules Rules (for example from association_rules()).
/// @param transactions Number of transactions N (support counts are divided by it).
/// @param labels Item labels (`labels[id]`).
/// @param label_top Number of highest-lift rules to number.
/// @return The plot.
/// @throws std::invalid_argument If rules is empty, N is zero, or an item id has no label.
/// @par Example
/// @code
/// const std::vector<dm::algorithms::AssociationRule> r{{{0}, {1}, 3, 0.75, 1.5}, {{1}, {0}, 3, 0.6, 1.5}};
/// std::println("{}", dm::algorithms::plot_rule_scatter(r, 10, {"a", "b"}, 0).subtitle_text()); // 2 rules; lift 1.5 to 1.5; highest: {a} => {b} (1.5)
/// @endcode
/// @par References
/// - M. Hahsler and S. Chelluboina (2011). Visualizing association rules: introduction to the R-extension package arulesViz. https://CRAN.R-project.org/package=arulesViz
/// @see plot_rule_matrix(), rule_graph()
[[nodiscard]] graphics::RPlot plot_rule_scatter(const std::vector<AssociationRule>& rules, std::size_t transactions,
                                                const std::vector<std::string>& labels, std::size_t label_top = 5);

/// @brief Grouped rule matrix: one row per distinct consequent and one column per antecedent
///        item (the @p max_items items occurring in the most rules); cell (C, i) is the largest
///        lift among rules with consequent C whose antecedent contains item i, and its text is
///        that number of rules.
///
/// Subtitle: "R rules: C consequents × I antecedent items (of J); colour = max lift, text = rules".
/// @param rules Rules.
/// @param labels Item labels.
/// @param max_items Most antecedent-item columns shown.
/// @return The heatmap plot (empty cells are NaN).
/// @throws std::invalid_argument If rules is empty, max_items is zero, or an id has no label.
/// @par Example
/// @code
/// const std::vector<dm::algorithms::AssociationRule> r{{{0, 2}, {1}, 3, 0.8, 2.0}, {{2}, {1}, 4, 0.7, 1.4}};
/// std::println("{}", dm::algorithms::plot_rule_matrix(r, {"a", "b", "c"}).subtitle_text()); // 2 rules: 1 consequents × 2 antecedent items (of 2); colour = max lift, text = rules
/// @endcode
/// @see plot_rule_scatter()
[[nodiscard]] graphics::RPlot plot_rule_matrix(const std::vector<AssociationRule>& rules, const std::vector<std::string>& labels,
                                               std::size_t max_items = 12);

/// @brief Rule graph: antecedent items in a left column, one small node per rule in the middle
///        (area ∝ support, fill darker with lift, labelled with its lift), consequent items in a
///        right column, and arrows item → rule → item. Shows the @p max_rules rules with the
///        highest lift.
/// @param rules Rules.
/// @param labels Item labels.
/// @param max_rules Most rules drawn.
/// @return The diagram.
/// @throws std::invalid_argument If rules is empty, max_rules is zero, or an id has no label.
/// @par Example
/// @code
/// const std::vector<dm::algorithms::AssociationRule> r{{{0}, {1}, 3, 0.75, 1.5}};
/// std::println("{}", dm::algorithms::rule_graph(r, {"bread", "milk"}).to_svg().find("milk") != std::string::npos); // true
/// @endcode
/// @see plot_rule_scatter(), plot_rule_matrix()
[[nodiscard]] graphics::Diagram rule_graph(const std::vector<AssociationRule>& rules, const std::vector<std::string>& labels,
                                           std::size_t max_rules = 10);

} // namespace datamunge::algorithms
