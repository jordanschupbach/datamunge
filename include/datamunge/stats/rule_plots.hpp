#pragma once
/// @file rule_plots.hpp
/// @brief Rule-based classifiers (ZeroR, OneR, rule lists, tree rules) drawn as rule tables with coverage and accuracy.

#include <datamunge/algorithms/one_r.hpp>
#include <datamunge/plot/plot.hpp>

#include <cstddef>
#include <string>
#include <utility>
#include <vector>

namespace datamunge::stats {

/// @brief One rule of a rule-based classifier with its coverage counts.
struct RuleRow {
    std::string condition;       ///< The IF part ("otherwise" for a default rule).
    std::string prediction;      ///< The THEN part.
    std::size_t covered{};       ///< Training rows the rule decides (first match for ordered lists).
    std::size_t correct{};       ///< Of those, rows whose label equals the prediction.
    std::size_t test_covered{};  ///< Held-out rows the rule decides.
    std::size_t test_correct{};  ///< Of those, correctly predicted.
};

/// @brief Options for plot_rule_list().
struct RuleListOptions {
    std::string title{"Rule list"}; ///< Title.
    bool show_test{false};          ///< Add held-out coverage and accuracy columns.
};

/// @brief A rule-based classifier drawn as a table: one row per rule with its coverage, share of
/// the rows, correct count and accuracy, the running share of rows decided so far, and optionally
/// the same on held-out rows.
///
/// Works for any classifier that decides each row by exactly one rule: ZeroR (one rule), OneR (one
/// rule per value of the chosen predictor plus a default), ordered decision lists, and the leaves
/// of a decision tree. Rules with accuracy below the overall training accuracy are highlighted in
/// orange. The subtitle gives the overall training (and test) accuracy.
/// @param rules Rules in decision order.
/// @param options Title and held-out columns.
/// @return The table figure.
/// @throws std::invalid_argument If there are no rules, a rule has more correct than covered rows, or no training row is covered.
/// @par Example
/// @code
/// const auto t = dm::stats::plot_rule_list({{"x = a", "yes", 6, 5}, {"x = b", "no", 4, 4}});
/// std::println("{}", t.subtitle_text()); // train 0.9 (9 of 10); orange: below the overall accuracy
/// @endcode
/// @par References
/// Holte, R. C. (1993). Very simple classification rules perform well on most commonly used datasets. Machine Learning, 11, 63–90.
/// @see one_r_rule_rows(), tree_rules()
[[nodiscard]] graphics::RPlot plot_rule_list(const std::vector<RuleRow>& rules, const RuleListOptions& options = {});

/// @brief Several rule-based classifiers in one table, with a model column, for side-by-side comparison.
///
/// As plot_rule_list() for each model in turn; shares and cumulative shares are within each model,
/// and a rule is highlighted when it is less accurate than its own model overall. The subtitle
/// gives each model's overall accuracy.
/// @param models (name, rules) pairs.
/// @param options Title and held-out columns.
/// @return The table figure.
/// @throws std::invalid_argument If there are no models, or as plot_rule_list() for any model.
/// @par Example
/// @code
/// const auto t = dm::stats::plot_rule_lists({{"ZeroR", {{"(always)", "no", 10, 6}}}, {"OneR", {{"x = a", "yes", 4, 4}, {"x = b", "no", 6, 6}}}});
/// std::println("{}", t.subtitle_text()); // ZeroR: train 0.6 (6 of 10) | OneR: train 1 (10 of 10)
/// @endcode
/// @see plot_rule_list()
[[nodiscard]] graphics::RPlot plot_rule_lists(const std::vector<std::pair<std::string, std::vector<RuleRow>>>& models,
                                              const RuleListOptions& options = {});

/// @brief The rules of a fitted OneR model, with training and optional held-out coverage.
///
/// One row "name = value" per value bucket of the chosen predictor, in ascending value order,
/// followed by an "otherwise" row for values not seen in training (which decide no training row).
/// Predictions and values are printed as integers.
/// @param trace Output of algorithms::one_r_train_trace().
/// @param names Predictor names, by feature index.
/// @param test_features Optional held-out rows.
/// @param test_labels Their labels.
/// @return The rule rows.
/// @throws std::invalid_argument If names is too short, the model is empty or the test inputs mismatch.
/// @par Example
/// @code
/// const auto t = dm::algorithms::one_r_train_trace({{0}, {0}, {1}}, {1, 1, 0});
/// std::println("{}", dm::stats::one_r_rule_rows(t, {"x"})[0].condition); // x = 0
/// @endcode
/// @see plot_rule_list()
[[nodiscard]] std::vector<RuleRow> one_r_rule_rows(const algorithms::OneRTrace& trace, const std::vector<std::string>& names,
                                                   const std::vector<std::vector<int>>& test_features = {},
                                                   const std::vector<int>& test_labels = {});

} // namespace datamunge::stats
