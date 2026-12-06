/** @file linear_model_plots.h
 *  @brief Numeric kernels and single-panel figures of linear-model diagnostics: Passing-Bablok
 *         lines, scaled prediction variance, spread-level, influence measures, Box-Cox profiles,
 *         Lenth factorial effects, and the coefficient, effect, marginal-means, influence,
 *         Box-Cox, spread-level, residual ACF, isotonic and method-comparison plots.
 *
 *  C++: datamunge/stats/linear_model_plots.hpp wraps this API. DataFrame/formula marshalling
 *  (building designs and reference grids, estimated marginal means, quantile fits) and the
 *  RLayout assembly of the multi-panel figures stay C++ in that wrapper; every panel is drawn here. Plot functions write layers and texts into a
 *  datamunge_plot_PlotBuilder (normally an empty plot); a failing verb leaves the layers written
 *  before it, as the C++ API does.
 */
#ifndef DATAMUNGE_STATS_LINEAR_MODEL_PLOTS_H
#define DATAMUNGE_STATS_LINEAR_MODEL_PLOTS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <datamunge/base/text.h>
#include <datamunge/base/view.h>
#include <datamunge/plot/plot.h>
#include <datamunge/stats/isotonic_regression.h>
#include <datamunge/stats/line_regression.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Polynomial model of a response-surface design (C++ DesignModel). */
typedef enum datamunge_stats_DesignModel {
  DATAMUNGE_STATS_DESIGN_FIRST_ORDER = 0, /**< Intercept and main effects. */
  DATAMUNGE_STATS_DESIGN_INTERACTION = 1, /**< Plus all two-factor interactions. */
  DATAMUNGE_STATS_DESIGN_SECOND_ORDER = 2 /**< Plus pure quadratics. */
} datamunge_stats_DesignModel;

/** @brief Spread-level regression (C++ SpreadLevel); arrays library-allocated, see _clear(). */
typedef struct datamunge_stats_SpreadLevel {
  double* log_fitted;       /**< log of positive fitted values. */
  double* log_abs_residual; /**< log of absolute studentized residuals. */
  size_t count;             /**< Number of usable cases. */
  double intercept;         /**< Least-squares intercept. */
  double slope;             /**< Least-squares slope b. */
  double power;             /**< Suggested variance-stabilizing power 1 - b. */
} datamunge_stats_SpreadLevel;

/** @brief Releases the arrays of @p s and zeroes it (accepts NULL). */
DATAMUNGE_C_API void datamunge_stats_SpreadLevel_clear(datamunge_stats_SpreadLevel* s);

/** @brief Case-deletion influence measures (numeric part of C++ InfluenceMeasures); arrays
 *         library-allocated, see _clear(). */
typedef struct datamunge_stats_InfluenceMeasures {
  double* leverage;    /**< Hat values (n). */
  double* studentized; /**< Externally studentized residuals (n). */
  double* cooks;       /**< Cook's distances (n). */
  double* dffits;      /**< DFFITS (n). */
  double* dfbetas;     /**< n x p row-major: scaled change in coefficient j when case i is deleted. */
  size_t n;            /**< Cases. */
  size_t p;            /**< Coefficients. */
} datamunge_stats_InfluenceMeasures;

/** @brief Releases the arrays of @p m and zeroes it (accepts NULL). */
DATAMUNGE_C_API void datamunge_stats_InfluenceMeasures_clear(datamunge_stats_InfluenceMeasures* m);

/** @brief Box-Cox profile log-likelihood (C++ BoxCoxProfile); arrays library-allocated, see _clear(). */
typedef struct datamunge_stats_BoxCoxProfile {
  double* lambda;         /**< Grid of transformation parameters. */
  double* log_likelihood; /**< Profile log-likelihood at each value. */
  size_t count;           /**< Grid size. */
  double estimate;        /**< Maximizing lambda (parabolic refinement inside the grid). */
  double lower;           /**< Lower confidence limit (NaN if outside the grid). */
  double upper;           /**< Upper confidence limit (NaN if outside the grid). */
  double cutoff;          /**< Drop from the maximum that defines the interval. */
} datamunge_stats_BoxCoxProfile;

/** @brief Releases the arrays of @p b and zeroes it (accepts NULL). */
DATAMUNGE_C_API void datamunge_stats_BoxCoxProfile_clear(datamunge_stats_BoxCoxProfile* b);

/** @brief Lenth analysis of two-level factorial effects (C++ FactorialEffects); library-allocated,
 *         see _clear(). */
typedef struct datamunge_stats_FactorialEffects {
  char** labels;              /**< Effect labels in Yates order (NUL-terminated). */
  double* effects;            /**< Mean at +1 minus mean at -1 of each effect column. */
  size_t count;               /**< Number of effects. */
  double pse;                 /**< Lenth's pseudo standard error. */
  double margin;              /**< Individual margin of error. */
  double simultaneous_margin; /**< Simultaneous margin of error. */
} datamunge_stats_FactorialEffects;

/** @brief Releases @p e and zeroes it (accepts NULL). */
DATAMUNGE_C_API void datamunge_stats_FactorialEffects_clear(datamunge_stats_FactorialEffects* e);

/** @brief One coefficient of a coefficient plot (C++ CoefficientEstimate, borrowed text). */
typedef struct datamunge_stats_CoefficientEstimateView {
  datamunge_text term; /**< Coefficient name. */
  double estimate;     /**< Point estimate. */
  double lower;        /**< Lower confidence limit. */
  double upper;        /**< Upper confidence limit. */
} datamunge_stats_CoefficientEstimateView;

/** @brief One model of a coefficient plot (C++ CoefficientSet, borrowed). */
typedef struct datamunge_stats_CoefficientSetView {
  datamunge_text model;                                /**< Legend label. */
  const datamunge_stats_CoefficientEstimateView* terms; /**< Coefficients in display order. */
  size_t count;                                        /**< Number of coefficients. */
} datamunge_stats_CoefficientSetView;

/** @brief An effect curve (C++ EffectCurve, borrowed). */
typedef struct datamunge_stats_EffectCurveView {
  datamunge_text term;           /**< Predictor column. */
  int categorical;               /**< Nonzero for a factor (x = 0, 1, ... and level labels). */
  const double* x;               /**< Predictor values or level positions. */
  size_t n;                      /**< Number of values. */
  const datamunge_text* levels;  /**< Factor levels. */
  size_t n_levels;               /**< Their count. */
  const double* estimate;        /**< Marginal mean at each value. */
  size_t n_estimate;             /**< Its length. */
  const double* lower;           /**< Lower pointwise limit. */
  size_t n_lower;                /**< Its length. */
  const double* upper;           /**< Upper pointwise limit. */
  size_t n_upper;                /**< Its length. */
  datamunge_text response;       /**< Response name (empty: "Fitted mean"). */
} datamunge_stats_EffectCurveView;

/** @brief A marginal-means comparison (C++ MarginalMeansComparison, borrowed). */
typedef struct datamunge_stats_MarginalMeansView {
  datamunge_text factor;        /**< Factor column. */
  const datamunge_text* levels; /**< Levels (k). */
  size_t k;                     /**< Number of levels. */
  const double* estimate;       /**< Marginal means (k). */
  const double* lower;          /**< Lower limits (k). */
  const double* upper;          /**< Upper limits (k). */
  const double* arrow;          /**< Comparison-arrow half lengths (k). */
  const double* p_values;       /**< k x k row-major adjusted pairwise p-values. */
  double level;                 /**< Confidence level. */
} datamunge_stats_MarginalMeansView;

/** @brief Passing-Bablok line: shifted median of the pairwise slopes, median residual intercept.
 *  Slopes are ordered by a stable merge sort (with +0 and -0 slopes tied at the median, the sign
 *  of a zero slope may differ from the C++ original's std::sort).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("passing_bablok_regression: sizes differ",
 *          "passing_bablok_regression: no pair with distinct x"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_passing_bablok_regression(const double* x, size_t nx, const double* y,
                                                                           size_t ny,
                                                                           datamunge_stats_LineCoefficients* out);

/** @brief Scaled prediction variance N f(x)'(F'F)^{-1} f(x) of a design at @p point.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("scaled_prediction_variance: one coordinate per
 *          factor", "...: fewer runs than model terms", "...: singular information matrix");
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_scaled_prediction_variance(datamunge_cmat_f64 runs,
                                                                            datamunge_stats_DesignModel model,
                                                                            const double* point, size_t n_point,
                                                                            double* out);

/** @brief Spread-level regression of log |studentized residual| on log fitted value over the
 *         cases with a positive fit and a finite nonzero residual.
 *  @param fitted Fitted values (n).  @param studentized Studentized residuals (n).
 *  @param out Receives the result (replaced on success).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("spread_level: fewer than three usable cases");
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_spread_level(const double* fitted, const double* studentized,
                                                              size_t n, datamunge_stats_SpreadLevel* out);

/** @brief Influence measures of a least-squares fit from its design rows and residuals.
 *  @param rows n design rows of @p p values.  @param n Rows.  @param p Coefficients.
 *  @param residuals n residuals.  @param n_labels Number of case labels (0 or n).
 *  @param out Receives the result (replaced on success).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("influence_measures: too few residual degrees of
 *          freedom", "influence_measures: one label per fitted row", "influence_measures: singular
 *          information matrix"); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_influence_measures(const datamunge_cvec_f64* rows, size_t n, size_t p,
                                                                    const double* residuals, size_t n_labels,
                                                                    datamunge_stats_InfluenceMeasures* out);

/** @brief Validates a Box-Cox grid.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT ("box_cox_profile: invalid grid") unless
 *          high > low and points >= 3. */
DATAMUNGE_C_API datamunge_status datamunge_stats_box_cox_check_grid(double low, double high, size_t points);

/** @brief Box-Cox profile log-likelihood over an evenly spaced grid of lambda.
 *  @param rows n design rows.  @param n Rows.  @param response n positive responses.
 *  @param low Grid start.  @param high Grid end.  @param points Grid size (>= 3).
 *  @param level Confidence level of the interval.  @param out Receives the result (replaced on success).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT (the grid check, "box_cox_profile: the response
 *          must be positive", least-squares and chi-square quantile errors); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_box_cox_profile(const datamunge_cvec_f64* rows, size_t n,
                                                                 const double* response, double low, double high,
                                                                 size_t points, double level,
                                                                 datamunge_stats_BoxCoxProfile* out);

/** @brief Effects of a two-level (+-1) factorial design with Lenth's PSE and margins.
 *  @param runs n x k design of +-1 entries (k in 1..20).  @param y n responses.  @param ny Their count.
 *  @param names Factor names (k; otherwise "A", "B", ...).  @param n_names Their count.
 *  @param max_order Highest interaction order (0: k).  @param out Receives the result (replaced on success).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("factorial_effects: design shape",
 *          "factorial_effects: entries must be ±1", t quantile errors); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_factorial_effects(datamunge_cmat_f64 runs, const double* y, size_t ny,
                                                                   const datamunge_text* names, size_t n_names,
                                                                   size_t max_order,
                                                                   datamunge_stats_FactorialEffects* out);

/** @brief Coefficient (forest) plot of one or more models with interval segments.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("plot_coefficients: no coefficients", verb
 *          errors); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_coefficients(datamunge_plot_PlotBuilder* p,
                                                                   const datamunge_stats_CoefficientSetView* models,
                                                                   size_t n_models);

/** @brief Influence bubble plot: studentized residual against leverage, area by Cook's distance,
 *         top three cases of each measure labelled (ties by case order).
 *  @param labels Case labels (at least n).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("plot_influence_bubble: no cases",
 *          "plot_influence_bubble: one label per case", verb errors); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_influence_bubble(datamunge_plot_PlotBuilder* p,
                                                                       const double* leverage,
                                                                       const double* studentized, const double* cooks,
                                                                       size_t n, size_t n_coefficients,
                                                                       const datamunge_text* labels, size_t n_labels);

/** @brief Effect plot: interval bars for a factor, a ribbon and line for a numeric predictor.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("plot_effect: empty effect", verb errors);
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_effect(datamunge_plot_PlotBuilder* p,
                                                             const datamunge_stats_EffectCurveView* e);

/** @brief Marginal means with confidence boxes, comparison arrows and Bonferroni p-values.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("plot_marginal_means: no levels", verb
 *          errors); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_marginal_means(datamunge_plot_PlotBuilder* p,
                                                                     const datamunge_stats_MarginalMeansView* c);

/** @brief Box-Cox profile with the maximum, the interval and the cut-off line.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("plot_box_cox: empty profile", verb errors);
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_box_cox(datamunge_plot_PlotBuilder* p, const double* lambda,
                                                              size_t n_lambda, const double* log_likelihood,
                                                              size_t n_log_likelihood, double estimate, double lower,
                                                              double upper, double cutoff);

/** @brief Spread-level scatter with its least-squares line.
 *  @return DATAMUNGE_OK; verb errors; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_spread_level(datamunge_plot_PlotBuilder* p,
                                                                   const double* log_fitted, size_t n_fitted,
                                                                   const double* log_abs_residual, size_t n_residual,
                                                                   double intercept, double slope, double power);

/** @brief Residual autocorrelations with +-1.96/sqrt(n) bounds and the Durbin-Watson statistic.
 *  @param max_lag Largest lag (0: min(n - 1, 10 log10 n)), clamped to [1, n - 1].
 *  @param durbin_watson_p Shown in the subtitle when finite.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("plot_residual_acf: need at least three
 *          residuals", acf errors, verb errors); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_residual_acf(datamunge_plot_PlotBuilder* p,
                                                                   const double* residuals, size_t n, size_t max_lag,
                                                                   double durbin_watson_p);

/** @brief Isotonic fit: data, pooled-block bands, the step function and level segments.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("plot_isotonic: one response per predictor
 *          value", "plot_isotonic: the fit has no blocks", verb errors); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_isotonic(datamunge_plot_PlotBuilder* p, const double* x,
                                                               size_t nx, const double* y, size_t ny,
                                                               const datamunge_stats_IsotonicBlock* blocks,
                                                               size_t n_blocks);

/** @brief Method-comparison plot of OLS, Deming, Passing-Bablok and Theil-Sen lines.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("plot_line_fits: need three or more pairs", line
 *          fit errors, verb errors); DATAMUNGE_OVERFLOW / DATAMUNGE_DOMAIN_ERROR (line fits);
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_line_fits(datamunge_plot_PlotBuilder* p, const double* x,
                                                                size_t nx, const double* y, size_t ny,
                                                                datamunge_text x_label, datamunge_text y_label,
                                                                double variance_ratio);

/** @brief Selects how a reference-grid cell is filled. */
typedef enum datamunge_stats_ReferenceKind {
  DATAMUNGE_STATS_REFERENCE_DEFAULT = 0, /**< Expand levels or use the numeric mean. */
  DATAMUNGE_STATS_REFERENCE_NUMBER,      /**< Use the stored numeric coordinate. */
  DATAMUNGE_STATS_REFERENCE_LABEL        /**< Use the stored label. */
} datamunge_stats_ReferenceKind;

/** @brief A fixed reference-grid value, or a request to use a column's default.
 *  @par Example
 *  @code
 *  const datamunge_stats_ReferenceCell cell = {.kind = DATAMUNGE_STATS_REFERENCE_NUMBER, .number = 2.5};
 *  @endcode
 *  @see datamunge_stats_reference_grid */
typedef struct datamunge_stats_ReferenceCell {
  datamunge_stats_ReferenceKind kind; /**< Selects the active value. */
  double number;                     /**< Coordinate for a numeric setting. */
  datamunge_text label;              /**< Byte view of a categorical setting. */
} datamunge_stats_ReferenceCell;

/** @brief The numeric mean or factor levels used for an unspecified setting.
 *  @par Example
 *  @code
 *  const datamunge_stats_ReferenceColumn column = {.mean = 3.5};
 *  @endcode
 *  @see datamunge_stats_reference_grid */
typedef struct datamunge_stats_ReferenceColumn {
  double mean;                 /**< Default numeric coordinate. */
  const datamunge_text* levels; /**< Factor levels in the fitted order. */
  size_t level_count;          /**< Number of factor levels. */
  bool categorical;            /**< Whether to expand factor levels. */
} datamunge_stats_ReferenceColumn;

/** @brief Owns a row-major reference grid and each row's setting index.
 *  @par Example
 *  @code
 *  datamunge_stats_ReferenceGrid grid = {0};
 *  datamunge_stats_ReferenceGrid_clear(&grid);
 *  @endcode
 *  @see datamunge_stats_reference_grid */
typedef struct datamunge_stats_ReferenceGrid {
  datamunge_stats_ReferenceCell* cells; /**< Owned cells. Labels borrow the input bytes. */
  size_t* settings;                    /**< Owned setting index per row. */
  size_t rows;                         /**< Number of expanded rows. */
} datamunge_stats_ReferenceGrid;

/** @brief Releases the reference-grid arrays and zeroes the record.
 *  @param grid An owned or zero-initialized grid, or NULL.
 *  @par Example
 *  @code
 *  datamunge_stats_ReferenceGrid grid = {0};
 *  datamunge_stats_ReferenceGrid_clear(&grid);
 *  @endcode
 *  @see datamunge_stats_reference_grid */
DATAMUNGE_C_API void datamunge_stats_ReferenceGrid_clear(datamunge_stats_ReferenceGrid* grid);

/** @brief Crosses unspecified factor levels and uses means for unspecified numeric predictors.
 *  For each setting, the last expanded factor varies fastest. Settings retain input order.
 *  @param columns Defaults in predictor order.
 *  @param column_count Number of predictors.
 *  @param settings Row-major fixed cells, with one cell per predictor and setting. Input label bytes outlive the result.
 *  @param setting_count Number of settings.
 *  @param out Empty destination, zeroed before expansion.
 *  @return DATAMUNGE_OK or a status describing invalid inputs or allocation failure.
 *  @par Example
 *  @code
 *  const datamunge_stats_ReferenceColumn predictor = {.mean = 2};
 *  const datamunge_stats_ReferenceCell specified = {0};
 *  datamunge_stats_ReferenceGrid grid = {0};
 *  datamunge_stats_reference_grid(&predictor, 1, &specified, 1, &grid);
 *  datamunge_stats_ReferenceGrid_clear(&grid);
 *  @endcode
 *  @see datamunge_stats_value_grid */
DATAMUNGE_C_API datamunge_status datamunge_stats_reference_grid(const datamunge_stats_ReferenceColumn* columns,
    size_t column_count, const datamunge_stats_ReferenceCell* settings, size_t setting_count,
    datamunge_stats_ReferenceGrid* out);

/* ------------------------------------------------------------------ stage 2: model-based kernels */

/** @brief Coefficient estimates with Student-t confidence limits (coefficient_set()).
 *  @param coefficients p estimates.  @param standard_errors p standard errors.
 *  @param names p coefficient names.  @param p Count.  @param df Residual degrees of freedom.
 *  @param level Confidence level in (0, 1).  @param intercept Keep a "(Intercept)" term.
 *  @param kept Receives the indices of the kept terms (room for p).
 *  @param lower Receives p lower limits.  @param upper Receives p upper limits.
 *  @param count Receives the number of kept terms.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("coefficient_set: level must be in (0, 1)",
 *          quantile errors). */
DATAMUNGE_C_API datamunge_status datamunge_stats_coefficient_set(const double* coefficients,
                                                                 const double* standard_errors,
                                                                 const datamunge_text* names, size_t p, size_t df,
                                                                 double level, bool intercept, size_t* kept,
                                                                 double* lower, double* upper, size_t* count);

/** @brief Checks that a rebuilt design reproduces a fit (model_design()).
 *  @param weighted Nonzero for a weighted fit.  @param rows Design rows.  @param cols Design columns.
 *  @param n_coefficients Fitted coefficients.  @param n_residuals Fitted residuals.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("model_design: weighted fits are not
 *          supported", "model_design: data do not reproduce the fitted design"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_model_design_check(int weighted, size_t rows, size_t cols,
                                                                    size_t n_coefficients, size_t n_residuals);

/** @brief Added-variable (partial regression) residuals of every non-intercept column.
 *  @param rows n design rows of p values.  @param names p column names.  @param response n values.
 *  @param terms Receives the column index of each result (room for p).
 *  @param x_residual Receives count x n column residuals, row-major (room for p x n).
 *  @param y_residual Receives count x n response residuals (room for p x n).
 *  @param slope Receives count slopes through the origin.  @param count Receives the count.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("added_variables: the model has no
 *          non-intercept coefficient", least-squares errors); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_added_variables(const datamunge_cvec_f64* rows, size_t n, size_t p,
                                                                 const datamunge_text* names, const double* response,
                                                                 size_t* terms, double* x_residual,
                                                                 double* y_residual, double* slope, size_t* count);

/** @brief Component-plus-residual values of the plain numeric design columns.
 *  @param rows n design rows.  @param columns m column indices.  @param coefficients Fitted
 *  coefficients.  @param residuals n residuals.
 *  @param x Receives m x n column values.  @param partial Receives m x n partial residuals.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("partial_residuals: no plain numeric
 *          coefficient"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_partial_residuals(const datamunge_cvec_f64* rows, size_t n,
                                                                   const size_t* columns, size_t m,
                                                                   const double* coefficients,
                                                                   const double* residuals, double* x,
                                                                   double* partial);

/** @brief Evenly spaced grid over the range of a column's present values.
 *  @param who Caller for messages.  @param column Column name.  @param values n present values.
 *  @param points Grid size (at least 2 are used).  @param out Receives max(points, 2) values.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("<who>: '<column>' has no values"). */
DATAMUNGE_C_API datamunge_status datamunge_stats_value_grid(const char* who, datamunge_text column,
                                                            const double* values, size_t n, size_t points,
                                                            double* out);

/** @brief Writes pairwise difference contrasts for the columns of @p contrasts.
 *  Rows enumerate pairs (i, j) with i < j in lexicographic order and contain
 *  +1 in column i, -1 in column j, and zeros elsewhere.
 *  @param contrasts Writable k(k-1)/2 by k matrix, with at least two columns.
 *  @return DATAMUNGE_OK or DATAMUNGE_INVALID_ARGUMENT for an invalid matrix.
 *  @par Example
 *  @code
 *  double contrast[2];
 *  datamunge_stats_marginal_means_contrasts(datamunge_mat_f64_of(contrast, 1, 2));
 *  @endcode
 *  @see datamunge_stats_marginal_means_arrows */
DATAMUNGE_C_API datamunge_status datamunge_stats_marginal_means_contrasts(datamunge_mat_f64 contrasts);

/** @brief Bonferroni pairwise p-values and comparison-arrow half lengths of k marginal means.
 *  @param k Levels (>= 2).  @param contrast_estimate k(k-1)/2 pairwise differences, pairs (i, j),
 *  i < j, in row order.  @param contrast_se Their standard errors.  @param df Residual df.
 *  @param level Confidence level.  @param p_values Receives k x k p-values (1 on the diagonal).
 *  @param arrow Receives k half lengths.
 *  @return DATAMUNGE_OK; distribution errors; DATAMUNGE_INVALID_ARGUMENT
 *          ("marginal_means_comparison: ..." singular arrow system); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_marginal_means_arrows(size_t k, const double* contrast_estimate,
                                                                       const double* contrast_se, double df,
                                                                       double level, double* p_values,
                                                                       double* arrow);

/** @brief Robust-regression diagnostics (C++ RobustDiagnostics); arrays library-allocated. */
typedef struct datamunge_stats_RobustDiagnostics {
  double* weights;                /**< Final IRLS weights. */
  size_t n_weights;               /**< Their number. */
  double* standardized_residuals; /**< n residuals divided by the robust scale. */
  double* robust_distances;       /**< n MCD distances of the predictors. */
  size_t n;                       /**< Cases. */
  double residual_cutoff;         /**< |standardized residual| cut-off (2.5). */
  double distance_cutoff;         /**< sqrt(chi^2_{p, 0.975}). */
  size_t* outliers;               /**< Rows beyond the residual cut-off. */
  size_t n_outliers;              /**< Their number. */
  size_t* leverage_points;        /**< Rows beyond the distance cut-off. */
  size_t n_leverage_points;       /**< Their number. */
} datamunge_stats_RobustDiagnostics;

/** @brief Releases @p d and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_stats_RobustDiagnostics_clear(datamunge_stats_RobustDiagnostics* d);

/** @brief Standardized residuals, MCD robust distances and the cases beyond their cut-offs.
 *  @param residuals n robust residuals.  @param weights IRLS weights.  @param scale Robust scale.
 *  @param predictors n x p predictor matrix (default MCD options).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("robust_diagnostics: predictor shape",
 *          "robust_diagnostics: zero robust scale"); MCD and quantile errors; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_robust_diagnostics(const double* residuals, size_t n,
                                                                    const double* weights, size_t n_weights,
                                                                    double scale, datamunge_cmat_f64 predictors,
                                                                    datamunge_stats_RobustDiagnostics* out);

/** @brief Curve model mean(x; theta): writes the value into @p out. */
typedef datamunge_status (*datamunge_stats_CurveFn)(void* user, double x, const double* theta, size_t p,
                                                     double* out);

/** @brief Profile t traces and pairwise |tau| surfaces of a nonlinear fit (C++ NlsProfile). */
typedef struct datamunge_stats_NlsProfile {
  char** names;     /**< p parameter names. */
  size_t p;         /**< Parameters. */
  size_t points;    /**< Grid size per parameter (odd, >= 5). */
  double* estimate; /**< p fitted parameters. */
  double* grid;     /**< p x points parameter values. */
  double* tau;      /**< p x points signed roots (signed zero where the refit failed). */
  double* trace;    /**< p x points x p refitted parameter vectors. */
  double* surface;  /**< p x p x points x points |tau| values; set for j < l, NaN elsewhere. */
} datamunge_stats_NlsProfile;

/** @brief Releases @p r and zeroes it (NULL is ignored). */
DATAMUNGE_C_API void datamunge_stats_NlsProfile_clear(datamunge_stats_NlsProfile* r);

/** @brief Profiles a nonlinear least-squares fit over +-width standard errors (nls_profile()).
 *  Failed refits contribute signed zero to the one-parameter trace and NaN to pairwise surfaces.
 *  DATAMUNGE_UNSUPPORTED from the curve aborts profiling. Other curve errors inside a refit
 *  are treated as failed refits. Curve errors without any free parameters are propagated.
 *  @param model Curve callback.  @param user Passed to @p model.
 *  @param parameters p fitted parameters.  @param covariance Their p x p covariance.
 *  @param residual_variance Fit residual variance.  @param residual_sum_squares Fit RSS.
 *  @param names n_names names (other than p: "θ1", ...).  @param width Half width in SEs.
 *  @param points Grid size (at least 5, made odd).  @param weights 0 or n weights.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("nls_profile: sizes or residual df",
 *          "nls_profile: one weight per observation"); errors of @p model outside the refits;
 *          DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_nls_profile(
    const double* x, size_t nx, const double* y, size_t ny, datamunge_stats_CurveFn model, void* user,
    const double* parameters, size_t p, datamunge_cmat_f64 covariance, double residual_variance,
    double residual_sum_squares, const datamunge_text* names, size_t n_names, double width, size_t points,
    const double* weights, size_t n_weights, datamunge_stats_NlsProfile* out);

/* ------------------------------------------------------------------ stage 2: panels */

/** @brief Added-variable panel: residual scatter and the slope line.
 *  @return DATAMUNGE_OK or verb errors. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_added_variable(datamunge_plot_PlotBuilder* p,
                                                                     const double* x_residual,
                                                                     const double* y_residual, size_t n,
                                                                     double slope, datamunge_text term,
                                                                     datamunge_text response);

/** @brief Component-plus-residual panel with a lowess smooth (when n >= 4).
 *  @return DATAMUNGE_OK, lowess or verb errors, DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_component_residual(datamunge_plot_PlotBuilder* p,
                                                                         const double* x, const double* partial,
                                                                         size_t n, double slope,
                                                                         datamunge_text term);

/** @brief Read-only influence measures (C++ InfluenceMeasures). */
typedef struct datamunge_stats_InfluenceView {
  const double* leverage;       /**< n hat values. */
  const double* studentized;    /**< n studentized residuals. */
  const double* cooks;          /**< n Cook's distances. */
  const double* dffits;         /**< n DFFITS. */
  const double* dfbetas;        /**< n x p DFBETAS, row-major. */
  size_t n;                     /**< Cases. */
  size_t p;                     /**< Coefficients. */
  const datamunge_text* names;  /**< p coefficient names. */
  const datamunge_text* labels; /**< Case labels. */
  size_t n_labels;              /**< Their number. */
} datamunge_stats_InfluenceView;

/** @brief One panel of the influence index plots: 0 Cook's distance, 1 DFFITS, 2 leverage,
 *         3 studentized residuals, 4 DFBETAS, 5 the influence bubble plot.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("plot_influence_index: no cases",
 *          "plot_influence_index: panel out of range", verb errors); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_influence_index_panel(datamunge_plot_PlotBuilder* p,
                                                                            const datamunge_stats_InfluenceView* m,
                                                                            size_t panel);

/** @brief Read-only interaction means (plot_interaction()). */
typedef struct datamunge_stats_InteractionView {
  datamunge_text x_name;               /**< x predictor. */
  datamunge_text trace_name;           /**< Trace factor. */
  datamunge_text response;             /**< Response name. */
  int categorical;                     /**< Nonzero when x is a factor. */
  const double* x;                     /**< n_x x values or level positions. */
  size_t n_x;                          /**< Their number. */
  const datamunge_text* x_levels;      /**< x levels (categorical x). */
  size_t n_x_levels;                   /**< Their number. */
  const datamunge_text* trace_levels;  /**< Trace levels. */
  size_t n_trace;                      /**< Their number. */
  const double* estimate;              /**< n_trace x n_x means, trace-major. */
  const double* lower;                 /**< Lower limits, same layout. */
  const double* upper;                 /**< Upper limits, same layout. */
} datamunge_stats_InteractionView;

/** @brief Interaction plot: one line (with ribbon or error bars) per trace level.
 *  @return DATAMUNGE_OK, verb errors or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_interaction(datamunge_plot_PlotBuilder* p,
                                                                  const datamunge_stats_InteractionView* v);

/** @brief Robust-regression weights panel (labels other than n: "1".."n").
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("plot_robust_diagnostics: no cases", verb
 *          errors); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_robust_weights(datamunge_plot_PlotBuilder* p,
                                                                     const double* weights, size_t n,
                                                                     const datamunge_text* labels, size_t n_labels);

/** @brief Standardized residuals against robust distances, flagged cases in red.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("plot_robust_diagnostics: no cases", verb
 *          errors); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_robust_residuals(
    datamunge_plot_PlotBuilder* p, const double* standardized_residuals, const double* robust_distances, size_t n,
    double residual_cutoff, double distance_cutoff, const datamunge_text* labels, size_t n_labels);

/** @brief One coefficient of a quantile-regression process with its band.
 *  @param ols NULL, or {least-squares coefficient, lower, upper} drawn in red.
 *  @return DATAMUNGE_OK or verb errors. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_quantile_process_panel(
    datamunge_plot_PlotBuilder* p, const double* quantiles, size_t n_quantiles, const double* estimate,
    const double* lower, const double* upper, datamunge_text name, const double* ols);

/** @brief Regression-quantile lines (fitted by the caller) over the complete data.
 *  @param intercepts n_quantiles intercepts.  @param slopes n_quantiles slopes.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("plot_quantile_fan: no quantile levels",
 *          "plot_quantile_fan: fewer than two complete rows", verb errors); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_quantile_fan(
    datamunge_plot_PlotBuilder* p, const double* x, const double* y, size_t n, const double* quantiles,
    size_t n_quantiles, const double* intercepts, const double* slopes, double ls_intercept, double ls_slope,
    datamunge_text response, datamunge_text predictor);

/** @brief Segmented-regression fit with breakpoints and their interval bands.
 *  @param interval_lower n_intervals lower limits.  @param interval_upper Upper limits.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("plot_segmented: one response per predictor
 *          value", verb errors); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_segmented(
    datamunge_plot_PlotBuilder* p, const double* x, size_t nx, const double* y, size_t ny, double origin,
    double value_at_origin, const double* breakpoints, size_t n_breakpoints, const double* slopes, size_t n_slopes,
    const double* interval_lower, const double* interval_upper, size_t n_intervals);

/** @brief Nonlinear fit with a delta-method confidence band.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("plot_nls_fit: sizes or residual df", verb
 *          errors); @p model errors; quantile errors; DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_nls_fit(datamunge_plot_PlotBuilder* p, const double* x,
                                                              size_t nx, const double* y, size_t ny,
                                                              datamunge_stats_CurveFn model, void* user,
                                                              const double* parameters, size_t n_parameters,
                                                              datamunge_cmat_f64 covariance, double level);

/** @brief Profile tau of one parameter (finite points only).
 *  @return DATAMUNGE_OK, verb errors or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_nls_profile_trace(datamunge_plot_PlotBuilder* p,
                                                                        const double* grid, const double* tau,
                                                                        size_t n, double estimate,
                                                                        datamunge_text name);

/** @brief Pairwise |tau| = 1, 2, 3 contours with the two profile traces.
 *  @param z ny rows of nx |tau| values.  @param trace_y nx values of parameter y refitted
 *  along x.  @param trace_x ny values of parameter x refitted along y.
 *  @return DATAMUNGE_OK, contour or verb errors. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_nls_profile_pair(
    datamunge_plot_PlotBuilder* p, const double* grid_x, size_t nx, const double* grid_y, size_t ny,
    const datamunge_cvec_f64* z, size_t nz, const double* trace_y, const double* trace_x, double estimate_x,
    double estimate_y, datamunge_text name_x, datamunge_text name_y);

/** @brief Means of a factor with intervals and the mean fitted value.
 *  @return DATAMUNGE_OK or verb errors. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_anova_means(
    datamunge_plot_PlotBuilder* p, const datamunge_text* levels, size_t k, const double* estimate,
    const double* lower, const double* upper, const double* fitted, size_t n_fitted, double level,
    datamunge_text factor, datamunge_text response);

/** @brief Sequential sums of squares as labelled horizontal bars (last row at the bottom).
 *  @return DATAMUNGE_OK, verb errors or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_anova_sums(datamunge_plot_PlotBuilder* p,
                                                                 const datamunge_text* terms, const double* sum_sq,
                                                                 const double* p_values, size_t n_rows);

/** @brief Main-effects panel of a two-level factorial (names: one per column).
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("plot_factorial: one name and response per
 *          run column/row", verb errors); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_factorial_main(datamunge_plot_PlotBuilder* p,
                                                                     datamunge_cmat_f64 runs, const double* y,
                                                                     size_t ny, const datamunge_text* names,
                                                                     size_t n_names);

/** @brief Interaction panel of the largest two-factor interaction in @p e.
 *  @return As datamunge_stats_plot_factorial_main(). */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_factorial_interaction(
    datamunge_plot_PlotBuilder* p, datamunge_cmat_f64 runs, const double* y, size_t ny, const datamunge_text* names,
    size_t n_names, const datamunge_stats_FactorialEffects* e);

/** @brief Half-normal plot of |effects| with the Lenth PSE line.
 *  @return DATAMUNGE_OK, quantile or verb errors, DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_factorial_half_normal(datamunge_plot_PlotBuilder* p,
                                                                            const datamunge_stats_FactorialEffects* e);

/** @brief Pareto chart of |effects| with the ME and SME margins.
 *  @return DATAMUNGE_OK, verb errors or DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_factorial_pareto(datamunge_plot_PlotBuilder* p,
                                                                       const datamunge_stats_FactorialEffects* e);

/** @brief A named design (C++ NamedDesign). */
typedef struct datamunge_stats_NamedDesignView {
  datamunge_text name;     /**< Legend label. */
  datamunge_cmat_f64 runs; /**< Runs by factors in coded units. */
} datamunge_stats_NamedDesignView;

/** @brief Scaled prediction variance of the first design: filled contours over x1, x2 (or a
 *         curve for one factor). Checks factor counts across all designs.
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("plot_design_variance: no designs",
 *          "plot_design_variance: factor counts differ", "scaled_prediction_variance: ...",
 *          verb errors); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_design_variance_surface(
    datamunge_plot_PlotBuilder* p, const datamunge_stats_NamedDesignView* designs, size_t n,
    datamunge_stats_DesignModel model, double radius);

/** @brief Fraction-of-design-space curves (2000 Halton points) of every design.
 *  @return As datamunge_stats_plot_design_variance_surface(). */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_fraction_design_space(
    datamunge_plot_PlotBuilder* p, const datamunge_stats_NamedDesignView* designs, size_t n,
    datamunge_stats_DesignModel model, double radius);

/** @brief Read-only fitted quadratic surface (C++ QuadraticSurface). */
typedef struct datamunge_stats_SurfaceView {
  double intercept;                 /**< b0. */
  const double* linear;             /**< k first-order coefficients. */
  size_t k;                         /**< Factors. */
  datamunge_cmat_f64 quadratic;     /**< B (at least k x k). */
  const double* stationary_point;   /**< Stationary point. */
  size_t n_stationary;              /**< Its length. */
  double stationary_response;       /**< Prediction there. */
  size_t kind;                      /**< datamunge_stats_StationaryKind value. */
} datamunge_stats_SurfaceView;

/** @brief Filled contours of a fitted quadratic surface over factors a, b (others at 0), the
 *         design runs, the steepest-ascent path and the stationary point.
 *  @param names n_names factor names (missing: "x<j+1>").
 *  @return DATAMUNGE_OK; DATAMUNGE_INVALID_ARGUMENT ("plot_response_surface: factor index out of
 *          range", prediction and verb errors); DATAMUNGE_NO_MEMORY. */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_response_surface(
    datamunge_plot_PlotBuilder* p, const datamunge_stats_SurfaceView* s, datamunge_cmat_f64 runs, size_t a, size_t b,
    double radius, const datamunge_text* names, size_t n_names);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_LINEAR_MODEL_PLOTS_H */
