/** @file mixed_model_plots.h
 *  @brief Figures for mixed, longitudinal and panel models (C API): caterpillar and normal
 *         Q-Q plots of conditional modes, spaghetti plots, shrinkage, residual panels,
 *         variance-component shares, covariance heatmaps, means over time, profile zeta plots,
 *         panel unit effects and repeated-measures profiles.
 *
 *  The functions work on plain data extracted from the fitted models; each panel is written
 *  onto a datamunge_plot_PlotBuilder (normally an empty plot) and the C++ wrapper lays the
 *  panels out in an RLayout. Profile functions evaluate the LMM profiled deviance through a
 *  datamunge_stats_LMMDevianceFn callback.
 *
 *  Errors: DATAMUNGE_INVALID_ARGUMENT (std::invalid_argument) with the C++ messages
 *  ("plot_caterpillar: level must be in (0, 1)", "plot_spaghetti: one time per row used in the
 *  fit", ...), the quantile errors of random/distributions.h, plot verb errors, callback errors
 *  and DATAMUNGE_NO_MEMORY.
 *
 *  C++: datamunge/stats/mixed_model_plots.hpp (plot_caterpillar(), plot_random_effects_qq(),
 *  plot_spaghetti(), plot_shrinkage(), plot_mixed_residuals(), variance_shares(),
 *  plot_variance_components(), plot_covariance_structure(), mmrm_cell_means(),
 *  plot_means_over_time(), profile_lmm(), plot_zeta(), plot_panel_effects(),
 *  plot_repeated_measures()) wraps this API; random_effect_sets() only copies model data and
 *  stays C++.
 */
#ifndef DATAMUNGE_STATS_MIXED_MODEL_PLOTS_H
#define DATAMUNGE_STATS_MIXED_MODEL_PLOTS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/base/view.h>
#include <datamunge/plot/plot.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

DATAMUNGE_C_BEGIN

/** @brief Conditional modes of one random-effect term (C++ `RandomEffectSet`); arrays are borrowed. */
typedef struct datamunge_stats_RandomEffectSet {
  datamunge_text term;          /**< Random-effect name, such as "(Intercept)". */
  const datamunge_text* groups; /**< Group labels. */
  size_t n_groups;              /**< Number of group labels. */
  const double* modes;          /**< Conditional modes, one per group. */
  size_t n_modes;               /**< Number of modes. */
  const double* sds;            /**< Conditional standard deviations, or NULL / 0 when unknown. */
  size_t n_sds;                 /**< Number of standard deviations. */
} datamunge_stats_RandomEffectSet;

/** @brief Profiled LMM deviance at a covariance parameter vector (C++ `LMM::deviance_at()`).
 *  @param theta The p parameters.
 *  @param p Their number.
 *  @param user Caller data.
 *  @param out Receives the deviance.
 *  @return DATAMUNGE_OK or an error, which the caller propagates (or, where documented, treats
 *          as an infinite deviance). */
typedef datamunge_status (*datamunge_stats_LMMDevianceFn)(const double* theta, size_t p, void* user, double* out);

/** @brief Caterpillar plots (C++ plot_caterpillar()): one panel per set with the groups sorted by
 *         their mode and, when SDs are given, @p level conditional intervals.
 *  @param panels @p n builders, one per set.
 *  @param sets The random-effect sets.
 *  @param n Number of sets (at least one).
 *  @param level Interval level in (0, 1).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_caterpillar: level must be in (0, 1)",
 *          "plot_caterpillar: no random effects", "plot_caterpillar: one label, mode and SD per
 *          group"), a plot verb error or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_caterpillar(datamunge_plot_PlotBuilder* const* panels,
                                                                 const datamunge_stats_RandomEffectSet* sets, size_t n,
                                                                 double level);

/** @brief Normal Q-Q plots of the conditional modes (C++ plot_random_effects_qq()), one panel per
 *         set, with a line through the quartiles.
 *  @param panels @p n builders.  @param sets The sets.  @param n Number of sets (at least one).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_random_effects_qq: no random effects",
 *          "plot_random_effects_qq: need at least three groups"), a plot verb error or
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_random_effects_qq(datamunge_plot_PlotBuilder* const* panels,
                                                                       const datamunge_stats_RandomEffectSet* sets,
                                                                       size_t n);

/** @brief Spaghetti panels (C++ plot_spaghetti()): observations, group fit and population fit
 *         over time for up to @p max_groups groups spread over the range of the first random
 *         effect.
 *  @param panels min(n_groups, max_groups) builders.
 *  @param response Response of each fitted row.  @param n Number of rows.
 *  @param fitted Conditional fitted values (n).  @param marginal Population fitted values (n).
 *  @param row_groups Group index of each row (n).
 *  @param group_labels Group labels.  @param n_groups Number of groups.
 *  @param first_effects First conditional mode of each group (n_groups).
 *  @param time Time of each row.  @param n_time Number of times (must be n).
 *  @param time_name Time axis label.
 *  @param max_groups Most groups shown (positive).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_spaghetti: one time per row used in the
 *          fit", "plot_spaghetti: max_groups must be positive"), a plot verb error or
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_spaghetti(
    datamunge_plot_PlotBuilder* const* panels, const double* response, size_t n, const double* fitted,
    const double* marginal, const size_t* row_groups, const datamunge_text* group_labels, size_t n_groups,
    const double* first_effects, const double* time, size_t n_time, datamunge_text time_name, size_t max_groups);

/** @brief Shrinkage of the unpooled group estimates towards the conditional modes (C++
 *         plot_shrinkage()); two random effects also draw the fitted 1.5 SD contour.
 *  @param p Builder.
 *  @param least_squares Unpooled estimates of each group (rows of at least n_names values;
 *         non-finite rows are skipped).
 *  @param modes Conditional modes of each group (rows of at least n_names values).
 *  @param groups Number of groups.
 *  @param names Random-effect names (one or two are used).  @param n_names Their number.
 *  @param covariance Random-effect covariance (read when n_names != 1).
 *  @return DATAMUNGE_OK, a plot verb error or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_shrinkage(datamunge_plot_PlotBuilder* p,
                                                               const datamunge_cvec_f64* least_squares,
                                                               const datamunge_cvec_f64* modes, size_t groups,
                                                               const datamunge_text* names, size_t n_names,
                                                               datamunge_cmat_f64 covariance);

/** @brief The three residual panels of C++ plot_mixed_residuals(): conditional, marginal and
 *         by-group (sorted by median) residuals.
 *  @param conditional,marginal,by_group The three builders.
 *  @param response Response (n).  @param n Number of rows.
 *  @param fitted Conditional fitted values (n).  @param residuals Conditional residuals (n).
 *  @param marginal_fit Population fitted values (n).
 *  @param row_groups Group of each row (n).
 *  @param group_labels Group labels.  @param groups Number of groups.
 *  @param group_variable Grouping variable name for the third title.
 *  @return DATAMUNGE_OK, a plot verb error or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_mixed_residuals(
    datamunge_plot_PlotBuilder* conditional, datamunge_plot_PlotBuilder* marginal, datamunge_plot_PlotBuilder* by_group,
    const double* response, size_t n, const double* fitted, const double* residuals, const double* marginal_fit,
    const size_t* row_groups, const datamunge_text* group_labels, size_t groups, datamunge_text group_variable);

/** @brief Variance shares of an LMM (C++ variance_shares(const LMM&, double)).
 *
 *  With @p profile (a single random intercept) the intraclass-correlation interval comes from the
 *  profiled deviance over theta: lower = {icc(lo), 1 - icc(hi)}, upper = {icc(hi), 1 - icc(lo)}.
 *  @param variances Component variances, residual last.  @param n Their number.
 *  @param profile Compute the profile-likelihood interval.
 *  @param theta Estimated theta (used with @p profile).
 *  @param level Interval level in (0, 1).
 *  @param deviance Deviance callback (used with @p profile; its errors are returned).
 *  @param user Callback data.
 *  @param shares Receives n shares.
 *  @param lower Receives two lower ends (with @p profile).
 *  @param upper Receives two upper ends (with @p profile).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("variance_shares: level must be in (0, 1)"),
 *          the chi-squared quantile errors or a callback error. */
DATAMUNGE_C_API datamunge_status datamunge_stats_lmm_variance_shares(const double* variances, size_t n, bool profile,
                                                                    double theta, double level,
                                                                    datamunge_stats_LMMDevianceFn deviance, void* user,
                                                                    double* shares, double* lower, double* upper);

/** @brief Variance shares of a variance-components fit with optional parametric-bootstrap
 *         intervals (C++ variance_shares(const VarianceComponentsFit&, ...)).
 *
 *  Each replicate draws normal random effects and residuals from MT19937-64(@p seed) with
 *  datamunge_random_normal() and refits; failed refits are skipped. Intervals are given when at
 *  least ten replicates succeed.
 *  @param variances Random block variances.  @param blocks Their number.
 *  @param residual_variance Residual variance.
 *  @param coefficients Fixed effects.  @param p Their number.
 *  @param effects Conditional modes per block (as datamunge_stats_variance_components_predict()).
 *  @param effect_counts Modes per block.  @param n_effects Number of effect blocks.
 *  @param reml Refit by REML.
 *  @param fixed_design Fixed design.
 *  @param random_designs Random designs.  @param random_count Their number.
 *  @param n_names Number of component names (must be random_count).
 *  @param bootstrap Replicates (0: none).
 *  @param level Interval level in (0, 1).
 *  @param seed Engine seed.
 *  @param shares Receives blocks + 1 shares.
 *  @param lower Receives blocks + 1 lower ends when *replicates >= 10.
 *  @param upper Receives blocks + 1 upper ends when *replicates >= 10.
 *  @param replicates Receives the number of successful replicates.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("variance_shares: level must be in (0, 1)",
 *          "variance_shares: one name and one variance per random design", "variance_shares:
 *          random designs must match the fixed design"), prediction errors or
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_variance_components_shares(
    const double* variances, size_t blocks, double residual_variance, const double* coefficients, size_t p,
    const double* const* effects, const size_t* effect_counts, size_t n_effects, bool reml,
    datamunge_cmat_f64 fixed_design, const datamunge_cmat_f64* random_designs, size_t random_count, size_t n_names,
    size_t bootstrap, double level, uint64_t seed, double* shares, double* lower, double* upper, size_t* replicates);

/** @brief Horizontal bars of variance shares with optional intervals (C++
 *         plot_variance_components()).
 *  @param p Builder.
 *  @param names Component names, residual last.  @param n_names Their number.
 *  @param shares Shares.  @param n_shares Their number (at least one, equal to n_names).
 *  @param lower Lower ends.  @param n_lower Their number (intervals drawn when both counts equal n_shares).
 *  @param upper Upper ends.  @param n_upper Their number.
 *  @param method How the intervals were obtained (appended to the subtitle when not empty).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_variance_components: no components"),
 *          a plot verb error or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_variance_components(
    datamunge_plot_PlotBuilder* p, const datamunge_text* names, size_t n_names, const double* shares, size_t n_shares,
    const double* lower, size_t n_lower, const double* upper, size_t n_upper, datamunge_text method);

/** @brief Covariance and correlation heatmaps (C++ plot_covariance_structure()).
 *  @param covariance_panel,correlation_panel The two builders.
 *  @param covariance Square matrix with positive variances.
 *  @param labels One label per row, or NULL / 0 for "1", "2", ...
 *  @param n_labels Number of labels.
 *  @param title Title prefix.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_covariance_structure: the matrix must be
 *          square", "plot_covariance_structure: one label per row", "plot_covariance_structure:
 *          variances must be positive"), heatmap errors or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_covariance_structure(datamunge_plot_PlotBuilder* covariance_panel,
                                                                          datamunge_plot_PlotBuilder* correlation_panel,
                                                                          datamunge_cmat_f64 covariance,
                                                                          const datamunge_text* labels, size_t n_labels,
                                                                          datamunge_text title);

/** @brief Arm-by-visit cell means of an MMRM means fit (C++ mmrm_cell_means()).
 *  @param coefficients Cell means, arm-major.  @param n_coefficients Their number (arms * visits).
 *  @param covariance Their covariance (arms * visits rows).
 *  @param arms Number of arms.  @param visits Number of visits.  @param reference Reference arm.
 *  @param means,se,difference,difference_se Each receives arms * visits values, arm-major.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("mmrm_cell_means: the fit needs one
 *          coefficient per arm × visit cell"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_mmrm_cell_means(const double* coefficients, size_t n_coefficients,
                                                                datamunge_cmat_f64 covariance, size_t arms,
                                                                size_t visits, size_t reference, double* means,
                                                                double* se, double* difference, double* difference_se);

/** @brief Adjusted means and differences from the reference arm over visits (C++
 *         plot_means_over_time()).
 *  @param means_panel,difference_panel The two builders.
 *  @param arms Arm names.  @param n_arms Their number.
 *  @param visits Visit names.  @param n_visits Their number.
 *  @param means Rows of means, one per arm.  @param n_means Number of rows.
 *  @param se Rows of standard errors.  @param n_se Number of rows.
 *  @param difference Rows of differences.  @param n_difference Number of rows.
 *  @param difference_se Rows of their standard errors.  @param n_difference_se Number of rows.
 *  @param reference Reference arm.
 *  @param level Interval level in (0, 1).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_means_over_time: level must be in (0,
 *          1)", "plot_means_over_time: inconsistent shapes"), a plot verb error or
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_means_over_time(
    datamunge_plot_PlotBuilder* means_panel, datamunge_plot_PlotBuilder* difference_panel, const datamunge_text* arms,
    size_t n_arms, const datamunge_text* visits, size_t n_visits, const datamunge_cvec_f64* means, size_t n_means,
    const datamunge_cvec_f64* se, size_t n_se, const datamunge_cvec_f64* difference, size_t n_difference,
    const datamunge_cvec_f64* difference_se, size_t n_difference_se, size_t reference, double level);

/** @brief Profile zeta of the LMM covariance parameters (C++ profile_lmm()).
 *
 *  The free parameters are minimised by cyclic golden-section search. Failed deviance evaluations
 *  of the one-parameter profiles are returned; in the pairwise profiles they give an infinite
 *  deviance.
 *  @param estimates Estimated theta (p values: the lower triangle of Lambda by rows).
 *  @param p Number of parameters.
 *  @param q Number of random effects (p = q (q + 1) / 2).
 *  @param deviance Deviance callback.  @param user Callback data.
 *  @param points Grid points per parameter (at least five).
 *  @param pair_points Grid points per pair axis (pairs are profiled when at least three).
 *  @param values Receives p * points grid values, parameter-major.
 *  @param zeta Receives p * points zeta values.
 *  @param pair_x Receives npairs * pair_points values, npairs = p (p - 1) / 2 when
 *         pair_points >= 3 (else 0); pairs in order (0,1), (0,2), ..., (1,2), ...
 *  @param pair_y Receives npairs * pair_points values.
 *  @param pair_root Receives npairs * pair_points * pair_points root deviances, [pair][x][y].
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("profile_lmm: need at least five points"), a
 *          callback error or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_lmm_profile(const double* estimates, size_t p, size_t q,
                                                            datamunge_stats_LMMDevianceFn deviance, void* user,
                                                            size_t points, size_t pair_points, double* values,
                                                            double* zeta, double* pair_x, double* pair_y,
                                                            double* pair_root);

/** @brief One pairwise profile of a zeta plot (C++ `ZetaProfile::Pair`); arrays are borrowed. */
typedef struct datamunge_stats_ZetaPair {
  size_t first;                /**< First parameter index. */
  size_t second;               /**< Second parameter index. */
  const double* x;             /**< Grid of the first parameter. */
  size_t nx;                   /**< Its length. */
  const double* y;             /**< Grid of the second parameter. */
  size_t ny;                   /**< Its length. */
  const datamunge_cvec_f64* root; /**< root[i] holds the root deviances at x[i] (passed to the contourer as rows). */
  size_t n_root;               /**< Number of rows. */
} datamunge_stats_ZetaPair;

/** @brief Zeta and pairwise-contour panels of a profile (C++ plot_zeta()).
 *  @param panels p + n_pairs builders.
 *  @param names Parameter names.  @param p Their number (at least one).
 *  @param estimates Estimates (p).
 *  @param values Grids, one row per parameter.  @param n_values Number of rows (must be p).
 *  @param zeta Zeta rows.  @param n_zeta Number of rows (must be p).
 *  @param pairs Pairwise profiles.  @param n_pairs Their number.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_zeta: empty profile"), quantile and plot
 *          verb errors or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_zeta(datamunge_plot_PlotBuilder* const* panels,
                                                          const datamunge_text* names, size_t p,
                                                          const double* estimates, const datamunge_cvec_f64* values,
                                                          size_t n_values, const datamunge_cvec_f64* zeta,
                                                          size_t n_zeta, const datamunge_stats_ZetaPair* pairs,
                                                          size_t n_pairs);

/** @brief Unit effects and within/between variation of a fixed-effects panel fit (C++
 *         plot_panel_effects()).
 *  @param effects_panel,variation_panel The two builders.
 *  @param unit_effects Estimated unit intercepts.  @param m Their number.
 *  @param unit_levels Unit label of each effect (m).
 *  @param outcome Outcome.  @param n Its length.
 *  @param predictors n x (n_names - 1) predictors.
 *  @param unit Unit of each row.  @param n_unit Its length (must be n).
 *  @param names Outcome name followed by the predictor names.  @param n_names Their number.
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_panel_effects: sizes of the outcome,
 *          predictors, units and names differ"), a plot verb error or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_panel_effects(
    datamunge_plot_PlotBuilder* effects_panel, datamunge_plot_PlotBuilder* variation_panel, const double* unit_effects,
    size_t m, const int64_t* unit_levels, const double* outcome, size_t n, datamunge_cmat_f64 predictors,
    const int64_t* unit, size_t n_unit, const datamunge_text* names, size_t n_names);

/** @brief Subject profiles and Cousineau-Morey within-subject intervals (C++
 *         plot_repeated_measures()).
 *  @param subjects_panel,means_panel The two builders.
 *  @param response Subjects x conditions.
 *  @param conditions Condition names.  @param n_conditions Their number (response columns).
 *  @param level Interval level in (0, 1).
 *  @return DATAMUNGE_OK, DATAMUNGE_INVALID_ARGUMENT ("plot_repeated_measures: level must be in (0,
 *          1)", "plot_repeated_measures: need two or more subjects and one name per condition"),
 *          quantile and plot verb errors or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_repeated_measures(datamunge_plot_PlotBuilder* subjects_panel,
                                                                       datamunge_plot_PlotBuilder* means_panel,
                                                                       datamunge_cmat_f64 response,
                                                                       const datamunge_text* conditions,
                                                                       size_t n_conditions, double level);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_MIXED_MODEL_PLOTS_H */
