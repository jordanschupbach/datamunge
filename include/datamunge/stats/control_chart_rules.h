/** @file control_chart_rules.h
 *  @brief Supplementary run rules (Western Electric, Nelson) for Shewhart charts, the
 *         decomposition of a Hotelling T-squared signal into variable contributions, and their
 *         plots.
 *
 *  Errors: DATAMUNGE_INVALID_ARGUMENT (std::invalid_argument) with the C++ messages
 *  ("run_rule_violations: sigma multiplier must be positive", "t2_decomposition: sizes do not
 *  match", ...), plot verb errors, DATAMUNGE_NO_MEMORY.
 *
 *  C++: datamunge/stats/control_chart_rules.hpp (RunRule, RuleSet, RuleViolation,
 *  run_rule_violations(), plot_run_rules(), T2Decomposition, t2_decomposition(),
 *  plot_t2_decomposition()) wraps this API.
 */
#ifndef DATAMUNGE_STATS_CONTROL_CHART_RULES_H
#define DATAMUNGE_STATS_CONTROL_CHART_RULES_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/base/view.h>
#include <datamunge/plot/plot.h>
#include <datamunge/stats/control_chart.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Run-rule patterns, numbered as Nelson (1984) except EIGHT_SAME_SIDE, the fourth
 *         Western Electric rule (C++ RunRule). */
typedef enum datamunge_stats_RunRule {
  DATAMUNGE_STATS_RUN_RULE_BEYOND_LIMITS = 1,        /**< One point beyond a control limit. */
  DATAMUNGE_STATS_RUN_RULE_NINE_SAME_SIDE = 2,       /**< Nine in a row on one side. */
  DATAMUNGE_STATS_RUN_RULE_SIX_TREND = 3,            /**< Six in a row increasing or decreasing. */
  DATAMUNGE_STATS_RUN_RULE_FOURTEEN_ALTERNATING = 4, /**< Fourteen in a row alternating. */
  DATAMUNGE_STATS_RUN_RULE_TWO_OF_THREE_A = 5,       /**< Two of three beyond 2 sigma, same side. */
  DATAMUNGE_STATS_RUN_RULE_FOUR_OF_FIVE_B = 6,       /**< Four of five beyond 1 sigma, same side. */
  DATAMUNGE_STATS_RUN_RULE_FIFTEEN_C = 7,            /**< Fifteen in a row within 1 sigma. */
  DATAMUNGE_STATS_RUN_RULE_EIGHT_OUTSIDE_C = 8,      /**< Eight in a row beyond 1 sigma. */
  DATAMUNGE_STATS_RUN_RULE_EIGHT_SAME_SIDE = 9       /**< Eight in a row on one side (WE rule 4). */
} datamunge_stats_RunRule;

/** @brief Rule sets (C++ RuleSet). */
typedef enum datamunge_stats_RuleSet {
  DATAMUNGE_STATS_RULE_SET_WESTERN_ELECTRIC = 0, /**< Rules 1, 5, 6 and eight on one side. */
  DATAMUNGE_STATS_RULE_SET_NELSON = 1            /**< Nelson's eight rules. */
} datamunge_stats_RuleSet;

/** @brief One run-rule signal (C++ RuleViolation, layout-identical). */
typedef struct datamunge_stats_RuleViolation {
  size_t position;              /**< Zero-based point position. */
  datamunge_stats_RunRule rule; /**< Pattern detected. */
} datamunge_stats_RuleViolation;

/** @brief Applies supplementary run rules to a Shewhart chart (C++ run_rule_violations()).
 *  @param points Chart points.  @param n Their number.
 *  @param rules Rule set.  @param sigma_multiplier The k used to place the limits.
 *  @param out Receives the violations ordered by position and rule (datamunge_alloc; NULL when
 *         there are none); release with datamunge_free().
 *  @param n_out Receives their number.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("run_rule_violations: sigma multiplier must
 *          be positive", "run_rule_violations: limits must bracket the centre line") or
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_run_rule_violations(const datamunge_stats_ControlChartPoint* points,
                                                                    size_t n, datamunge_stats_RuleSet rules,
                                                                    double sigma_multiplier,
                                                                    datamunge_stats_RuleViolation** out,
                                                                    size_t* n_out);

/** @brief Control chart with run-rule signals (C++ plot_run_rules()).
 *  @param p Builder (normally an empty plot).
 *  @param title Chart title (" with run rules" is appended).  @param statistic Vertical label.
 *  @param points Chart points.  @param n Their number.
 *  @param rules Rule set.  @param sigma_multiplier The k used to place the limits.
 *  @return As datamunge_stats_run_rule_violations(), DATAMUNGE_INVALID_ARGUMENT
 *          ("plot_run_rules: empty chart") or a plot verb error. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_run_rules(datamunge_plot_PlotBuilder* p, datamunge_text title,
                                                               datamunge_text statistic,
                                                               const datamunge_stats_ControlChartPoint* points,
                                                               size_t n, datamunge_stats_RuleSet rules,
                                                               double sigma_multiplier);

/** @brief Scalars of a T-squared decomposition (C++ T2Decomposition without its vectors). */
typedef struct datamunge_stats_T2Decomposition {
  double total;          /**< T^2 = (x - mu)' Sigma^-1 (x - mu). */
  double critical;       /**< chi^2_1 quantile at 1 - alpha. */
  double total_critical; /**< chi^2_p quantile at 1 - alpha. */
} datamunge_stats_T2Decomposition;

/** @brief Mason-Tracy-Young decomposition of a T-squared signal for known parameters (C++
 *         t2_decomposition()).
 *  @param observation The observation (n_observation values).
 *  @param target Mean vector (p = n_target values).
 *  @param covariance Covariance (p x p, positive definite).
 *  @param alpha Level of the critical values.
 *  @param out Receives the scalars.
 *  @param unconditional Receives p unconditional terms (room for p).
 *  @param conditional Receives p conditional terms (room for p).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("t2_decomposition: sizes do not match",
 *          "t2_decomposition: alpha must lie in (0, 1)", "t2_decomposition: covariance must be
 *          positive definite"), a quantile error or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_t2_decomposition(const double* observation, size_t n_observation,
                                                                 const double* target, size_t n_target,
                                                                 datamunge_cmat_f64 covariance, double alpha,
                                                                 datamunge_stats_T2Decomposition* out,
                                                                 double* unconditional, double* conditional);

/** @brief T-squared decomposition plot (C++ plot_t2_decomposition()).
 *  @param p Builder (normally an empty plot).
 *  @param d The scalars.
 *  @param unconditional Unconditional terms.  @param n_unconditional Their number (p).
 *  @param conditional Conditional terms.  @param n_conditional Their number.
 *  @param names Variable names, or none (n_names 0: "X1", ...).
 *  @param n_names Their number.
 *  @param title Plot title (empty: "T² decomposition").
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_t2_decomposition: empty
 *          decomposition", "plot_t2_decomposition: one name per variable"), a plot verb error or
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_t2_decomposition(
    datamunge_plot_PlotBuilder* p, const datamunge_stats_T2Decomposition* d, const double* unconditional,
    size_t n_unconditional, const double* conditional, size_t n_conditional, const datamunge_text* names,
    size_t n_names, datamunge_text title);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_CONTROL_CHART_RULES_H */
