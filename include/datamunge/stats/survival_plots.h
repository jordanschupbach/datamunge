/** @file survival_plots.h
 *  @brief Native survival, cumulative-hazard, Cox and interval-censoring plots.
 *  C++: datamunge/stats/survival_plots.hpp.
 */
#ifndef DATAMUNGE_STATS_SURVIVAL_PLOTS_H
#define DATAMUNGE_STATS_SURVIVAL_PLOTS_H

#include <datamunge/plot/diagram.h>
#include <datamunge/plot/interval_layers.h>
#include <datamunge/stats/aft.h>
#include <datamunge/stats/cox_counting.h>
#include <datamunge/stats/multistate.h>
#include <datamunge/stats/survival.h>
#include <datamunge/stats/turnbull.h>

DATAMUNGE_C_BEGIN

/** @brief Right-censored observations and optional display groups.
 *  @par Example
 *  @code
 *  const datamunge_stats_SurvivalObservation data[] = {{1, true}, {2, false}, {3, true}};
 *  const datamunge_stats_SurvivalPlotSample sample = {data, 3, NULL, 0, NULL, 0};
 *  (void)sample;
 *  @endcode
 */
typedef struct datamunge_stats_SurvivalPlotSample {
  const datamunge_stats_SurvivalObservation* observations; /**< Original follow-up records. */
  size_t count;                                           /**< Number of records. */
  const int* groups;                                      /**< One integer group per record, when supplied. */
  size_t group_count;                                     /**< Length of groups, or zero for a single curve. */
  const datamunge_text* labels;                           /**< One display label per distinct group, in increasing group order. */
  size_t label_count;                                     /**< Number of labels, or zero for automatic names. */
} datamunge_stats_SurvivalPlotSample;

/** @brief Configuration for a Kaplan–Meier figure.
 *  @par Example
 *  @code
 *  const datamunge_stats_SurvivalCurveOptions options = {.confidence = .95, .medians = true, .log_rank = true};
 *  (void)options;
 *  @endcode
 */
typedef struct datamunge_stats_SurvivalCurveOptions {
  double confidence;            /**< Coverage in [0, 1); zero omits the bands. */
  datamunge_cvec_f64 risk_times; /**< Table times, or an empty view for five equally spaced times. */
  bool medians;                 /**< Draw a reference line to each reached median. */
  bool log_rank;                /**< Show the log-rank test when there are multiple groups. */
} datamunge_stats_SurvivalCurveOptions;

/** @brief Draws grouped Kaplan–Meier curves and a number-at-risk table.
 *  @param plot Destination panel.
 *  @param sample Follow-up records and optional groups and labels.
 *  @param options Band and annotation settings; NULL uses 95% bands, medians and the log-rank annotation.
 *  @return DATAMUNGE_OK or an estimation, invalid argument, allocation or plot status.
 *  @par Example
 *  @code
 *  const datamunge_stats_SurvivalObservation data[] = {{1, true}, {2, false}, {3, true}};
 *  const datamunge_stats_SurvivalPlotSample sample = {data, 3, NULL, 0, NULL, 0};
 *  datamunge_plot_RPlot* scene = NULL;
 *  if (datamunge_plot_RPlot_create(&scene) == DATAMUNGE_OK) {
 *    datamunge_plot_PlotBuilder plot = datamunge_plot_RPlot_builder(scene);
 *    datamunge_stats_plot_survival_curves(&plot, &sample, NULL);
 *    datamunge_plot_RPlot_free(scene);
 *  }
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_survival_curves(datamunge_plot_PlotBuilder* plot,
    const datamunge_stats_SurvivalPlotSample* sample, const datamunge_stats_SurvivalCurveOptions* options);

/** @brief Draws Nelson–Aalen cumulative-hazard curves and their log-time diagnostic.
 *  @param hazard Destination panel for cumulative hazards and confidence bands.
 *  @param loglog Destination panel for log hazard against log time.
 *  @param sample Follow-up records and optional groups and labels.
 *  @param confidence Coverage of the bands, strictly between zero and one.
 *  @return DATAMUNGE_OK or an estimation, invalid argument, allocation or plot status.
 *  @par Example
 *  @code
 *  const datamunge_stats_SurvivalObservation data[] = {{1, true}, {2, false}, {3, true}};
 *  const datamunge_stats_SurvivalPlotSample sample = {data, 3, NULL, 0, NULL, 0};
 *  datamunge_plot_RPlot *a = NULL, *b = NULL;
 *  if (datamunge_plot_RPlot_create(&a) == DATAMUNGE_OK && datamunge_plot_RPlot_create(&b) == DATAMUNGE_OK) {
 *    datamunge_plot_PlotBuilder hazard = datamunge_plot_RPlot_builder(a);
 *    datamunge_plot_PlotBuilder loglog = datamunge_plot_RPlot_builder(b);
 *    datamunge_stats_plot_cumulative_hazard(&hazard, &loglog, &sample, .95);
 *  }
 *  datamunge_plot_RPlot_free(a);
 *  datamunge_plot_RPlot_free(b);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_cumulative_hazard(datamunge_plot_PlotBuilder* hazard,
    datamunge_plot_PlotBuilder* loglog, const datamunge_stats_SurvivalPlotSample* sample, double confidence);

/** @brief Draws Wald intervals for log hazard ratios with labels on the ratio scale.
 *  @param plot Destination panel.
 *  @param coefficients Log hazard ratios, at least one.
 *  @param standard_errors Nonnegative standard errors in coefficient order.
 *  @param names One display label per coefficient.
 *  @param count Number of labels.
 *  @param level Confidence coverage in (0, 1).
 *  @return DATAMUNGE_OK or an invalid argument, allocation, estimation or plot status.
 *  @par Example
 *  @code
 *  const double beta[] = {.4}, se[] = {.1};
 *  const datamunge_text names[] = {{"age", 3}};
 *  datamunge_plot_RPlot* scene = NULL;
 *  if (datamunge_plot_RPlot_create(&scene) == DATAMUNGE_OK) {
 *    datamunge_plot_PlotBuilder plot = datamunge_plot_RPlot_builder(scene);
 *    datamunge_stats_plot_hazard_ratios(&plot, datamunge_cvec_f64_of(beta, 1), datamunge_cvec_f64_of(se, 1), names, 1, .95);
 *    datamunge_plot_RPlot_free(scene);
 *  }
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_hazard_ratios(datamunge_plot_PlotBuilder* plot,
    datamunge_cvec_f64 coefficients, datamunge_cvec_f64 standard_errors, const datamunge_text* names, size_t count,
    double level);

/** @brief Draws scaled Schoenfeld residuals and a LOWESS smooth for one Cox coefficient.
 *  @param plot Destination panel.
 *  @param time Transformed event times.
 *  @param residual Scaled Schoenfeld residuals, with nonfinite values omitted.
 *  @param coefficient Log hazard coefficient.
 *  @param statistic Proportional-hazards test statistic.
 *  @param p_value Proportional-hazards test p-value.
 *  @param name Covariate label.
 *  @return DATAMUNGE_OK or an invalid argument, allocation, estimation or plot status.
 *  @par Example
 *  @code
 *  const double time[] = {1, 2}, residual[] = {-.1, .2};
 *  datamunge_plot_RPlot* scene = NULL;
 *  if (datamunge_plot_RPlot_create(&scene) == DATAMUNGE_OK) {
 *    datamunge_plot_PlotBuilder plot = datamunge_plot_RPlot_builder(scene);
 *    datamunge_stats_plot_schoenfeld_panel(&plot, datamunge_cvec_f64_of(time, 2), datamunge_cvec_f64_of(residual, 2), .1, 2, .15,
 *          (datamunge_text){"age", 3});
 *    datamunge_plot_RPlot_free(scene);
 *  }
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_schoenfeld_panel(datamunge_plot_PlotBuilder* plot,
    datamunge_cvec_f64 time, datamunge_cvec_f64 residual, double coefficient, double statistic, double p_value,
    datamunge_text name);

/** @brief Draws martingale residuals against one Cox covariate, with a LOWESS curve.
 *  @param plot Destination panel.
 *  @param covariate One value per record.
 *  @param residual Martingale residuals in record order.
 *  @param name Covariate label.
 *  @return DATAMUNGE_OK or an invalid argument, allocation, estimation or plot status.
 *  @par Example
 *  @code
 *  const double age[] = {40, 50}, residual[] = {-.2, .4};
 *  datamunge_plot_RPlot* scene = NULL;
 *  if (datamunge_plot_RPlot_create(&scene) == DATAMUNGE_OK) {
 *    datamunge_plot_PlotBuilder plot = datamunge_plot_RPlot_builder(scene);
 *    datamunge_stats_plot_cox_martingale(&plot, datamunge_cvec_f64_of(age, 2), datamunge_cvec_f64_of(residual, 2),
 *          (datamunge_text){"age", 3});
 *    datamunge_plot_RPlot_free(scene);
 *  }
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_cox_martingale(datamunge_plot_PlotBuilder* plot,
    datamunge_cvec_f64 covariate, datamunge_cvec_f64 residual, datamunge_text name);

/** @brief Draws Cox deviance residuals by record, highlighting absolute values above 2.5.
 *  @param plot Destination panel.
 *  @param residual Deviance residuals in record order.
 *  @return DATAMUNGE_OK or an invalid argument, allocation, estimation or plot status.
 *  @par Example
 *  @code
 *  const double residual[] = {-.7, .2, 3};
 *  datamunge_plot_RPlot* scene = NULL;
 *  if (datamunge_plot_RPlot_create(&scene) == DATAMUNGE_OK) {
 *    datamunge_plot_PlotBuilder plot = datamunge_plot_RPlot_builder(scene);
 *    datamunge_stats_plot_cox_deviance(&plot, datamunge_cvec_f64_of(residual, 3));
 *    datamunge_plot_RPlot_free(scene);
 *  }
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_cox_deviance(datamunge_plot_PlotBuilder* plot,
    datamunge_cvec_f64 residual);

/** @brief Compares restricted means with the area under each Kaplan–Meier curve shaded to the horizon.
 *  @param plot Destination panel.
 *  @param sample Follow-up records with exactly two groups and two display labels.
 *  @param tau Integration horizon, positive and within both groups’ follow-up ranges.
 *  @param confidence Interval coverage in (0, 1).
 *  @return DATAMUNGE_OK or an invalid argument, allocation, estimation or plot status.
 *  @par Example
 *  @code
 *  const datamunge_stats_SurvivalObservation rows[] = {{1, true}, {3, false}, {2, true}, {3, false}};
 *  const int group[] = {0, 0, 1, 1};
 *  const datamunge_text names[] = {{"A", 1}, {"B", 1}};
 *  const datamunge_stats_SurvivalPlotSample sample = {rows, 4, group, 4, names, 2};
 *  datamunge_plot_RPlot* scene = NULL;
 *  if (datamunge_plot_RPlot_create(&scene) == DATAMUNGE_OK) {
 *    datamunge_plot_PlotBuilder plot = datamunge_plot_RPlot_builder(scene);
 *    datamunge_stats_plot_rmst(&plot, &sample, 2, .95);
 *    datamunge_plot_RPlot_free(scene);
 *  }
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_rmst(datamunge_plot_PlotBuilder* plot,
    const datamunge_stats_SurvivalPlotSample* sample, double tau, double confidence);

/** @brief Draws a Turnbull survival estimate with a shaded box over each support interval.
 *  @param plot Destination panel.
 *  @param intervals Fitted support intervals in estimator order, at least one.
 *  @param count Number of intervals.
 *  @return DATAMUNGE_OK or an invalid argument, allocation, estimation or plot status.
 *  @par Example
 *  @code
 *  const datamunge_stats_TurnbullInterval intervals[] = {{1, 2, 0, .6}, {3, 4, 0, .4}};
 *  datamunge_plot_RPlot* scene = NULL;
 *  if (datamunge_plot_RPlot_create(&scene) == DATAMUNGE_OK) {
 *    datamunge_plot_PlotBuilder plot = datamunge_plot_RPlot_builder(scene);
 *    datamunge_stats_plot_turnbull(&plot, intervals, 2);
 *    datamunge_plot_RPlot_free(scene);
 *  }
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_turnbull(datamunge_plot_PlotBuilder* plot,
    const datamunge_stats_TurnbullInterval* intervals, size_t count);

/** @brief Borrowed covariate profiles and their display labels for an adjusted-survival figure.
 *  @par Example
 *  @code
 *  const double age[] = {60};
 *  const datamunge_cvec_f64 rows[] = {datamunge_cvec_f64_of(age, 1)};
 *  const datamunge_text labels[] = {{"age 60", 6}};
 *  const datamunge_stats_SurvivalProfiles profiles = {rows, 1, labels, 1};
 *  (void)profiles;
 *  @endcode
 */
typedef struct datamunge_stats_SurvivalProfiles {
  const datamunge_cvec_f64* rows; /**< One vector of covariate values per curve. */
  size_t count;                 /**< Number of vectors; at least one. */
  const datamunge_text* labels;   /**< Display names in profile order. */
  size_t label_count;           /**< Number of names; must equal count. */
} datamunge_stats_SurvivalProfiles;

/** @brief Draws adjusted survival curves for profiles within one counting-process Cox stratum.
 *  @param plot Destination panel.
 *  @param fit Fitted model, borrowed during the call.
 *  @param profiles Covariate rows and display labels.
 *  @param horizon Positive upper display time.
 *  @param stratum Baseline stratum to use.
 *  @return DATAMUNGE_OK or an invalid argument, prediction, allocation or plot status.
 *  @par Example
 *  @code
 *  double beta[] = {.4}, ref[] = {0}, time[] = {1, 2}, hazard[] = {.25, .7};
 *  datamunge_stats_CoxBaseline baseline = {0, 2, time, hazard};
 *  const datamunge_stats_CoxCountingFit fit = {.p = 1, .coefficients = beta, .reference = ref,
 *      .n_baselines = 1, .baselines = &baseline};
 *  const double age[] = {1};
 *  const datamunge_cvec_f64 rows[] = {datamunge_cvec_f64_of(age, 1)};
 *  const datamunge_text labels[] = {{"treated", 7}};
 *  const datamunge_stats_SurvivalProfiles profiles = {rows, 1, labels, 1};
 *  datamunge_plot_RPlot* scene = NULL;
 *  if (datamunge_plot_RPlot_create(&scene) == DATAMUNGE_OK) {
 *    datamunge_plot_PlotBuilder plot = datamunge_plot_RPlot_builder(scene);
 *    datamunge_stats_plot_adjusted_cox_counting(&plot, &fit, &profiles, 3, 0);
 *    datamunge_plot_RPlot_free(scene);
 *  }
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_adjusted_cox_counting(datamunge_plot_PlotBuilder* plot,
    const datamunge_stats_CoxCountingFit* fit, const datamunge_stats_SurvivalProfiles* profiles, double horizon, int stratum);

/** @brief Draws adjusted survival curves from a proportional-hazards Cox fit.
 *  @param plot Destination panel.
 *  @param fit Fitted model, borrowed during the call.
 *  @param profiles Covariate rows and display labels.
 *  @param horizon Positive upper display time.
 *  @return DATAMUNGE_OK or an invalid argument, prediction, allocation or plot status.
 *  @par Example
 *  @code
 *  double beta[] = {.4}, ref[] = {0}, time[] = {1, 2}, log_hazard[] = {-2, -1};
 *  const datamunge_stats_CoxPHFit fit = {.p = 1, .coefficients = beta, .reference = ref, .n_event_times = 2,
 *      .event_times = time, .log_baseline_cumulative_hazard = log_hazard};
 *  const double age[] = {1};
 *  const datamunge_cvec_f64 rows[] = {datamunge_cvec_f64_of(age, 1)};
 *  const datamunge_text labels[] = {{"treated", 7}};
 *  const datamunge_stats_SurvivalProfiles profiles = {rows, 1, labels, 1};
 *  datamunge_plot_RPlot* scene = NULL;
 *  if (datamunge_plot_RPlot_create(&scene) == DATAMUNGE_OK) {
 *    datamunge_plot_PlotBuilder plot = datamunge_plot_RPlot_builder(scene);
 *    datamunge_stats_plot_adjusted_cox_ph(&plot, &fit, &profiles, 3);
 *    datamunge_plot_RPlot_free(scene);
 *  }
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_adjusted_cox_ph(datamunge_plot_PlotBuilder* plot,
    const datamunge_stats_CoxPHFit* fit, const datamunge_stats_SurvivalProfiles* profiles, double horizon);

/** @brief Draws adjusted AFT curves and marks predicted medians within the displayed horizon.
 *  @param plot Destination panel.
 *  @param fit Fitted model, borrowed during the call.
 *  @param profiles Covariate rows and display labels; the intercept is already in the fit.
 *  @param horizon Positive upper display time.
 *  @return DATAMUNGE_OK or an invalid argument, prediction, allocation or plot status.
 *  @par Example
 *  @code
 *  double beta[] = {0, .4};
 *  const datamunge_stats_AftFit fit = {.distribution = DATAMUNGE_STATS_AFT_WEIBULL,
 *      .coefficient_count = 2, .coefficients = beta, .scale = 1};
 *  const double age[] = {1};
 *  const datamunge_cvec_f64 rows[] = {datamunge_cvec_f64_of(age, 1)};
 *  const datamunge_text labels[] = {{"treated", 7}};
 *  const datamunge_stats_SurvivalProfiles profiles = {rows, 1, labels, 1};
 *  datamunge_plot_RPlot* scene = NULL;
 *  if (datamunge_plot_RPlot_create(&scene) == DATAMUNGE_OK) {
 *    datamunge_plot_PlotBuilder plot = datamunge_plot_RPlot_builder(scene);
 *    datamunge_stats_plot_adjusted_aft(&plot, &fit, &profiles, 3);
 *    datamunge_plot_RPlot_free(scene);
 *  }
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_adjusted_aft(datamunge_plot_PlotBuilder* plot,
    const datamunge_stats_AftFit* fit, const datamunge_stats_SurvivalProfiles* profiles, double horizon);


/** @brief Draws standardized AFT residual survival and its probability plot.
 *  @param survival Destination for empirical and fitted residual survival curves.
 *  @param probability Destination for the probability plot.
 *  @param fit Estimated AFT model.
 *  @param times Positive exact or right-censored times used by the fit.
 *  @param count Number of times, at least one.
 *  @param covariates One row per time, omitting the intercept.
 *  @return DATAMUNGE_OK or an invalid argument, estimation, allocation or plot status.
 *  @par Example
 *  @code
 *  double beta[] = {0, .4};
 *  const datamunge_stats_AftFit fit = {.distribution = DATAMUNGE_STATS_AFT_WEIBULL,
 *      .coefficient_count = 2, .coefficients = beta, .scale = 1};
 *  const datamunge_stats_CensoredTime times[] = {{1, 1}, {2, 2}, {3, 3}};
 *  const double x[] = {0, 1, 0};
 *  datamunge_plot_RPlot *left = NULL, *right = NULL;
 *  if (datamunge_plot_RPlot_create(&left) == DATAMUNGE_OK && datamunge_plot_RPlot_create(&right) == DATAMUNGE_OK) {
 *    datamunge_plot_PlotBuilder a = datamunge_plot_RPlot_builder(left), b = datamunge_plot_RPlot_builder(right);
 *    datamunge_stats_plot_aft_check(&a, &b, &fit, times, 3, datamunge_cmat_f64_of(x, 3, 1));
 *  }
 *  datamunge_plot_RPlot_free(left);
 *  datamunge_plot_RPlot_free(right);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_aft_check(datamunge_plot_PlotBuilder* survival,
    datamunge_plot_PlotBuilder* probability, const datamunge_stats_AftFit* fit,
    const datamunge_stats_CensoredTime* times, size_t count, datamunge_cmat_f64 covariates);

/** @brief Draws predicted versus observed survival and Greenwood intervals by prediction group.
 *  @param plot Destination panel.
 *  @param observations Right-censored records.
 *  @param count Number of records.
 *  @param predicted Predicted survival probabilities in [0, 1], one per record.
 *  @param horizon Time at which to compare predicted and observed survival.
 *  @param groups Number of equal-sized rank groups, between two and count.
 *  @return DATAMUNGE_OK or an invalid argument, allocation, estimation or plot status.
 *  @par Example
 *  @code
 *  const datamunge_stats_SurvivalObservation data[] = {{1, true}, {2, true}, {3, false}, {4, false}};
 *  const double predicted[] = {.2, .3, .7, .8};
 *  datamunge_plot_RPlot* scene = NULL;
 *  if (datamunge_plot_RPlot_create(&scene) == DATAMUNGE_OK) {
 *    datamunge_plot_PlotBuilder plot = datamunge_plot_RPlot_builder(scene);
 *    datamunge_stats_plot_survival_calibration(&plot, data, 4, datamunge_cvec_f64_of(predicted, 4), 2, 2);
 *    datamunge_plot_RPlot_free(scene);
 *  }
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_survival_calibration(datamunge_plot_PlotBuilder* plot,
    const datamunge_stats_SurvivalObservation* observations, size_t count, datamunge_cvec_f64 predicted,
    double horizon, size_t groups);

/** @brief Compares IPCW Brier scores over time for fitted survival models and Kaplan–Meier.
 *  @param plot Destination panel.
 *  @param observations Right-censored records.
 *  @param count Number of records.
 *  @param models One subject-by-time matrix of survival probabilities per model.
 *  @param model_count Number of models, at least one.
 *  @param names Display labels in model order.
 *  @param name_count Number of labels; must match model_count.
 *  @param times Increasing evaluation times.
 *  @return DATAMUNGE_OK or an invalid argument, allocation, estimation or plot status.
 *  @par Example
 *  @code
 *  const datamunge_stats_SurvivalObservation data[] = {{1, true}, {2, true}, {3, false}};
 *  const double evaluation[] = {1, 2}, scores[] = {.5, .2, .8, .6, .9, .8};
 *  const datamunge_cmat_f64 models[] = {datamunge_cmat_f64_of(scores, 3, 2)};
 *  const datamunge_text names[] = {{"model", 5}};
 *  datamunge_plot_RPlot* scene = NULL;
 *  if (datamunge_plot_RPlot_create(&scene) == DATAMUNGE_OK) {
 *    datamunge_plot_PlotBuilder plot = datamunge_plot_RPlot_builder(scene);
 *    datamunge_stats_plot_prediction_error(&plot, data, 3, models, 1, names, 1, datamunge_cvec_f64_of(evaluation, 2));
 *    datamunge_plot_RPlot_free(scene);
 *  }
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_prediction_error(datamunge_plot_PlotBuilder* plot,
    const datamunge_stats_SurvivalObservation* observations, size_t count, const datamunge_cmat_f64* models,
    size_t model_count, const datamunge_text* names, size_t name_count, datamunge_cvec_f64 times);

/** @brief Draws competing-risk cumulative incidence with grouped lines or stacked bands.
 *  @param observations Follow-up records and one-based cause codes (zero for censoring).
 *  @param count Number of records.
 *  @param groups Optional group per record.
 *  @param group_count Number of group entries, zero for an implicit single group.
 *  @param causes Display names for consecutive cause codes beginning at one.
 *  @param cause_count Number of cause names, at least one.
 *  @param labels Optional labels in ascending group order.
 *  @param label_count Number of labels, zero for automatic labels.
 *  @param stacked True for one stacked panel per group. Otherwise draws one panel per cause, with Gray's tests when grouped.
 *  @param panel Returns an empty builder for each successive panel index.
 *  @param context Caller state passed to the panel provider.
 *  @param grid Receives the layout dimensions on success.
 *  @return DATAMUNGE_OK or an invalid argument, estimation, allocation, callback or plot status.
 *  @par Example
 *  @code
 *  #include <datamunge/stats/survival_plots.h>
 *  static datamunge_status panel(void* scene, size_t index, datamunge_plot_PlotBuilder* out) {
 *    if (index) return DATAMUNGE_INVALID_ARGUMENT;
 *    *out = datamunge_plot_RPlot_builder(scene);
 *    return DATAMUNGE_OK;
 *  }
 *  int main(void) {
 *    const datamunge_stats_CompetingRiskObservation rows[] = {{1, 1}, {2, 0}};
 *    const datamunge_text causes[] = {{"relapse", 7}};
 *    datamunge_plot_RPlot* scene = NULL;
 *    if (datamunge_plot_RPlot_create(&scene) != DATAMUNGE_OK) return 1;
 *    datamunge_plot_SmallMultipleGrid grid;
 *    datamunge_status status = datamunge_stats_plot_cumulative_incidence(rows, 2, NULL, 0,
 *        causes, 1, NULL, 0, false, panel, scene, &grid);
 *    datamunge_plot_RPlot_free(scene);
 *    return status != DATAMUNGE_OK;
 *  }
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_cumulative_incidence(
    const datamunge_stats_CompetingRiskObservation* observations, size_t count, const int* groups, size_t group_count,
    const datamunge_text* causes, size_t cause_count, const datamunge_text* labels, size_t label_count,
    bool stacked, datamunge_plot_FacetPanel panel, void* context, datamunge_plot_SmallMultipleGrid* grid);

/** @brief Creates a state diagram with transition counts and the number starting in each state.
 *  @param records Subject intervals, with zero-based state indices.
 *  @param count Number of records.
 *  @param states Display label for each state.
 *  @param state_count Number of states, at least one.
 *  @param positions Node centres in diagram units.
 *  @param position_count Number of centres, one per state.
 *  @param out Receives an owned diagram, released with datamunge_plot_Diagram_free().
 *  @return DATAMUNGE_OK or an invalid argument, allocation or diagram status.
 *  @par Example
 *  @code
 *  const datamunge_stats_MultiStateRecord rows[] = {{0, 1, 0, 1, 0}};
 *  const datamunge_text states[] = {{"Well", 4}, {"Ill", 3}};
 *  const datamunge_plot_DiagramPoint positions[] = {{0, 0}, {5, 0}};
 *  datamunge_plot_Diagram* diagram = NULL;
 *  datamunge_stats_plot_multistate_diagram(rows, 1, states, 2, positions, 2, &diagram);
 *  datamunge_plot_Diagram_free(diagram);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_multistate_diagram(
    const datamunge_stats_MultiStateRecord* records, size_t count, const datamunge_text* states, size_t state_count,
    const datamunge_plot_DiagramPoint* positions, size_t position_count, datamunge_plot_Diagram** out);

/** @brief Draws stacked Aalen–Johansen state occupation probabilities.
 *  @param plot Destination panel.
 *  @param times Estimator time grid.
 *  @param initial Initial probability for each state.
 *  @param probabilities One row per time and one column per state.
 *  @param states State display names in column order.
 *  @param count Number of names.
 *  @return DATAMUNGE_OK or an invalid argument, allocation or plot status.
 *  @par Example
 *  @code
 *  const double t[] = {1}, initial[] = {1, 0}, p[] = {.6, .4};
 *  const datamunge_text states[] = {{"Well", 4}, {"Ill", 3}};
 *  datamunge_plot_RPlot* scene = NULL;
 *  if (datamunge_plot_RPlot_create(&scene) == DATAMUNGE_OK) {
 *    datamunge_plot_PlotBuilder plot = datamunge_plot_RPlot_builder(scene);
 *    datamunge_stats_plot_state_occupation(&plot, datamunge_cvec_f64_of(t, 1), datamunge_cvec_f64_of(initial, 2),
 *        datamunge_cmat_f64_of(p, 1, 2), states, 2);
 *    datamunge_plot_RPlot_free(scene);
 *  }
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_state_occupation(datamunge_plot_PlotBuilder* plot,
    datamunge_cvec_f64 times, datamunge_cvec_f64 initial, datamunge_cmat_f64 probabilities,
    const datamunge_text* states, size_t count);

/** @brief Draws time-dependent ROC curves and an AUC trajectory using inverse censoring weights.
 *  @param roc Destination panel for the ROC curves.
 *  @param curve Destination panel for the AUC trajectory.
 *  @param observations Right-censored follow-up.
 *  @param count Number of records.
 *  @param marker Finite scores by record, higher meaning earlier predicted events. Ties advance as one threshold.
 *  @param horizons One to six times for the ROC curves.
 *  @param times Optional increasing time grid for the AUC trajectory; empty chooses 40 points spanning the horizons.
 *  @return DATAMUNGE_OK or an invalid argument, estimation, allocation or plot status.
 *  @par Example
 *  @code
 *  const datamunge_stats_SurvivalObservation rows[] = {{1, true}, {2, true}, {3, false}};
 *  const double marker[] = {3, 2, 1}, t[] = {1, 2};
 *  datamunge_plot_RPlot *a = NULL, *b = NULL;
 *  if (datamunge_plot_RPlot_create(&a) == DATAMUNGE_OK && datamunge_plot_RPlot_create(&b) == DATAMUNGE_OK) {
 *    datamunge_plot_PlotBuilder roc = datamunge_plot_RPlot_builder(a), auc = datamunge_plot_RPlot_builder(b);
 *    datamunge_stats_plot_time_dependent_roc(&roc, &auc, rows, 3, datamunge_cvec_f64_of(marker, 3),
 *        datamunge_cvec_f64_of(t, 2), datamunge_cvec_f64_of(t, 2));
 *  }
 *  datamunge_plot_RPlot_free(a);
 *  datamunge_plot_RPlot_free(b);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_time_dependent_roc(datamunge_plot_PlotBuilder* roc,
    datamunge_plot_PlotBuilder* curve, const datamunge_stats_SurvivalObservation* observations, size_t count,
    datamunge_cvec_f64 marker, datamunge_cvec_f64 horizons, datamunge_cvec_f64 times);

/** @brief Draws a recurrent-event chart and the mean cumulative function with delayed entry.
 *  @param chart Destination for the subject event chart.
 *  @param mcf Destination for the mean cumulative function and its confidence bands.
 *  @param records Counting-process intervals.
 *  @param count Number of records.
 *  @param ids One subject identifier per record.
 *  @param id_count Number of identifiers.
 *  @param groups Optional group labels by record.
 *  @param group_count Number of group labels, zero for an implicit single group.
 *  @param labels Optional display names in ascending group order.
 *  @param label_count Number of display names, zero for automatic labels.
 *  @param max_subjects Maximum number of subjects displayed in the event chart.
 *  @return DATAMUNGE_OK or an invalid argument, estimation, allocation or plot status.
 *  @par Example
 *  @code
 *  const datamunge_stats_CountingRecord rows[] = {{0, 1, true}, {1, 2, false}, {0, 3, true}};
 *  const int ids[] = {0, 0, 1};
 *  datamunge_plot_RPlot *a = NULL, *b = NULL;
 *  if (datamunge_plot_RPlot_create(&a) == DATAMUNGE_OK && datamunge_plot_RPlot_create(&b) == DATAMUNGE_OK) {
 *    datamunge_plot_PlotBuilder chart = datamunge_plot_RPlot_builder(a), mcf = datamunge_plot_RPlot_builder(b);
 *    datamunge_stats_plot_recurrent_events(&chart, &mcf, rows, 3, ids, 3, NULL, 0, NULL, 0, 2);
 *  }
 *  datamunge_plot_RPlot_free(a);
 *  datamunge_plot_RPlot_free(b);
 *  @endcode
 */
DATAMUNGE_C_API datamunge_status datamunge_stats_plot_recurrent_events(datamunge_plot_PlotBuilder* chart,
    datamunge_plot_PlotBuilder* mcf, const datamunge_stats_CountingRecord* records, size_t count,
    const int* ids, size_t id_count, const int* groups, size_t group_count,
    const datamunge_text* labels, size_t label_count, size_t max_subjects);

DATAMUNGE_C_END

#endif /* DATAMUNGE_STATS_SURVIVAL_PLOTS_H */
