/** @file rule_plots.h
 *  @brief Rule tables for rule-based classifiers in C: one row per rule with its coverage and
 *         accuracy (optionally on held-out data), drawn as a table figure, and the rule rows of a
 *         OneR model.
 *
 *  Errors: DATAMUNGE_INVALID_ARGUMENT (std::invalid_argument) with the C++ messages, table and
 *  plot verb errors, DATAMUNGE_NO_MEMORY.
 *
 *  C++: datamunge/stats/rule_plots.hpp (RuleRow, RuleListOptions, plot_rule_list(),
 *  plot_rule_lists(), one_r_rule_rows()) wraps this API.
 */
#ifndef DATAMUNGE_STATS_RULE_PLOTS_H
#define DATAMUNGE_STATS_RULE_PLOTS_H

#include <datamunge/algorithms/one_r.h>
#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/base/view.h>
#include <datamunge/plot/plot.h>
#include <stdbool.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief One rule and its counts (C++ `RuleRow`). The texts are borrowed on input; in a
 *         datamunge_stats_RuleRowList they are owned by the list. */
typedef struct datamunge_stats_RuleRow {
  datamunge_text condition;  /**< The IF part ("otherwise" for a default rule). */
  datamunge_text prediction; /**< The THEN part. */
  size_t covered;            /**< Training rows the rule decides. */
  size_t correct;            /**< Of those, rows whose label equals the prediction. */
  size_t test_covered;       /**< Held-out rows the rule decides. */
  size_t test_correct;       /**< Of those, correctly predicted. */
} datamunge_stats_RuleRow;

/** @brief Options of the rule tables (C++ `RuleListOptions`). */
typedef struct datamunge_stats_RuleListOptions {
  datamunge_text title; /**< Title. */
  bool show_test;       /**< Add held-out coverage and accuracy columns. */
} datamunge_stats_RuleListOptions;

/** @brief The C++ defaults: title "Rule list", no test columns.
 *  @return The options. */
DATAMUNGE_C_API datamunge_stats_RuleListOptions datamunge_stats_RuleListOptions_default(void);

/** @brief One named rule list of datamunge_stats_plot_rule_lists() (borrowed). */
typedef struct datamunge_stats_RuleModelView {
  datamunge_text name;                  /**< Model name. */
  const datamunge_stats_RuleRow* rules; /**< Its rules, in order. */
  size_t n_rules;                       /**< Number of rules. */
} datamunge_stats_RuleModelView;

/** @brief A table of the rules with coverage, share, accuracy and cumulative share; rows less
 *         accurate than the list overall are highlighted (plot_rule_list()).
 *  @param p The plot to write into (normally an empty plot).
 *  @param rules The rules.  @param n Number of rules.
 *  @param options Options (NULL for the defaults).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_rule_list: no rules", "plot_rule_list:
 *          correct exceeds covered", "plot_rule_list: no training row is covered", table errors),
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_rule_list(datamunge_plot_PlotBuilder* p,
                                                               const datamunge_stats_RuleRow* rules, size_t n,
                                                               const datamunge_stats_RuleListOptions* options);

/** @brief Several rule lists in one table with a leading model column (plot_rule_lists()).
 *  @param p The plot to write into (normally an empty plot).
 *  @param models The lists.  @param n Number of lists.
 *  @param options Options (NULL for the defaults).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_rule_lists: no models", and the errors of
 *          datamunge_stats_plot_rule_list() for each list), DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_rule_lists(datamunge_plot_PlotBuilder* p,
                                                                const datamunge_stats_RuleModelView* models, size_t n,
                                                                const datamunge_stats_RuleListOptions* options);

/** @brief Library-owned rule rows. Release with datamunge_stats_RuleRowList_free(). */
typedef struct datamunge_stats_RuleRowList {
  datamunge_stats_RuleRow* rows; /**< The rows; their texts are owned by the list. */
  size_t size;                   /**< Number of rows. */
} datamunge_stats_RuleRowList;

/** @brief Releases the rows and their texts and zeroes @p list (NULL is accepted). */
DATAMUNGE_C_API void datamunge_stats_RuleRowList_free(datamunge_stats_RuleRowList* list);

/** @brief The rules of a OneR model, one per value bucket of the chosen feature ("<name> =
 *         <value>"), then "otherwise" with the default class, with training counts and the
 *         counts on optional held-out rows (one_r_rule_rows()).
 *  @param trace The OneR training trace (candidates, their buckets and the model; the tallies
 *         are not read). The last candidate of the chosen feature is used.
 *  @param names Feature names.  @param n_names Their number.
 *  @param test_features Held-out feature rows.  @param n_test Their number.
 *  @param test_labels One label per held-out row.  @param n_test_labels Their number.
 *  @param out Receives the rows (zeroed first).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("one_r_rule_rows: empty model", "...: no name
 *          for the chosen feature", "...: one test label per test row", "...: trace has no
 *          candidate for the chosen feature", "...: test row lacks the chosen feature"),
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_one_r_rule_rows(const datamunge_algorithms_OneRTrace* trace,
                                                                const datamunge_text* names, size_t n_names,
                                                                const datamunge_cvec_i32* test_features, size_t n_test,
                                                                const int* test_labels, size_t n_test_labels,
                                                                datamunge_stats_RuleRowList* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_RULE_PLOTS_H */
