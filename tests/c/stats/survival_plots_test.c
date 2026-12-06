/** @file survival_plots_test.c
 *  @brief Native survival, cumulative-hazard and diagnostic plot checks.
 */
#include <datamunge/stats/survival_plots.h>

#include "../check.h"
#include <math.h>

/** @brief Finds a layer by its kind and label. */
static const datamunge_plot_DataSeriesView* layer(const datamunge_plot_PlotView* view,
    datamunge_plot_DataSeriesKind kind, const char* name) {
  const size_t length = strlen(name);
  for (size_t i = 0; i < view->n_series; ++i) {
    const datamunge_plot_DataSeriesView* series = &view->series[i];
    if (series->kind == kind && series->label.size == length && !memcmp(series->label.data, name, length)) return series;
  }
  return NULL;
}

/** @brief Checks forest labels, reference and row colours, including a strided input. */
static void check_hazard_ratios(void) {
  const double beta[] = {.8, 100, -.7, 100, 0}, se[] = {.1, .1, .1};
  const datamunge_text names[] = {{"rise", 4}, {"fall", 4}, {"null", 4}};
  const datamunge_cvec_f64 coefficients = {beta, 3, 2};
  datamunge_plot_RPlot* scene = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&scene));
  datamunge_plot_PlotBuilder plot = datamunge_plot_RPlot_builder(scene);
  CHECK_OK(datamunge_stats_plot_hazard_ratios(&plot, coefficients, datamunge_cvec_f64_of(se, 3), names, 3, .95));
  datamunge_plot_PlotView view = {0};
  datamunge_plot_RPlot_view(scene, &view);
  CHECK(view.n_series == 2 && view.n_ablines == 1 && view.ablines[0].vertical);
  CHECK(view.n_y_tick_labels == 3 && strstr(view.y_tick_labels[0].data, "rise  2.23 (") != NULL);
  if (view.n_series == 2 && view.series[1].n_point_colors == 3) {
    CHECK_NEAR(view.series[1].point_colors[0].r, 220, 0);
    CHECK_NEAR(view.series[1].point_colors[1].b, 235, 0);
    CHECK_NEAR(view.series[1].point_colors[2].r, 107, 0);
  }
  CHECK_STATUS(datamunge_stats_plot_hazard_ratios(&plot, coefficients, datamunge_cvec_f64_of(se, 3), names, 3, 1),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_hazard_ratios: level must be in (0, 1)");
  datamunge_plot_RPlot_free(scene);
}

/** @brief Checks diagnostic filtering, LOWESS and outlier highlighting. */
static void check_cox_panels(void) {
  const double x[] = {5, 4, 3, 2, 1};
  const double scaled[] = {-.3, -.1, NAN, .4, .2};
  const double residual[] = {-3, -.5, 0, .5, 1};
  const datamunge_cvec_f64 t = datamunge_cvec_f64_of(x, 5);
  const datamunge_cvec_f64 r = datamunge_cvec_f64_of(residual, 5);
  datamunge_plot_RPlot *sch = NULL, *mart = NULL, *dev = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&sch));
  CHECK_OK(datamunge_plot_RPlot_create(&mart));
  CHECK_OK(datamunge_plot_RPlot_create(&dev));
  datamunge_plot_PlotBuilder a = datamunge_plot_RPlot_builder(sch), b = datamunge_plot_RPlot_builder(mart);
  datamunge_plot_PlotBuilder c = datamunge_plot_RPlot_builder(dev);
  const datamunge_text age = {"age", 3};
  CHECK_OK(datamunge_stats_plot_schoenfeld_panel(&a, t, datamunge_cvec_f64_of(scaled, 5), .2, 2, .03, age));
  CHECK_OK(datamunge_stats_plot_cox_martingale(&b, t, r, age));
  CHECK_OK(datamunge_stats_plot_cox_deviance(&c, r));
  datamunge_plot_PlotView view = {0};
  datamunge_plot_RPlot_view(sch, &view);
  CHECK(view.n_series == 2 && view.series[0].nx == 4);
  CHECK(layer(&view, DATAMUNGE_PLOT_KIND_LINE, "lowess β(t)") != NULL);
  CHECK(strstr(view.subtitle.data, "p = 0.0300") != NULL);
  datamunge_plot_RPlot_view(mart, &view);
  CHECK(layer(&view, DATAMUNGE_PLOT_KIND_LINE, "lowess") != NULL);
  datamunge_plot_RPlot_view(dev, &view);
  CHECK(view.n_ablines == 3);
  CHECK(view.n_series == 2 && view.series[1].nx == 1);
  CHECK_STR(view.subtitle.data, "1 beyond ±2.5 (red)");
  datamunge_plot_RPlot_free(sch);
  datamunge_plot_RPlot_free(mart);
  datamunge_plot_RPlot_free(dev);
}

/** @brief Checks shading at the RMST horizon and extension of a right-censored support box. */
static void check_rmst_turnbull(const datamunge_stats_SurvivalPlotSample* sample) {
  datamunge_plot_RPlot *rmst = NULL, *turnbull = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&rmst));
  CHECK_OK(datamunge_plot_RPlot_create(&turnbull));
  datamunge_plot_PlotBuilder a = datamunge_plot_RPlot_builder(rmst), b = datamunge_plot_RPlot_builder(turnbull);
  CHECK_OK(datamunge_stats_plot_rmst(&a, sample, 2.5, .95));
  const datamunge_stats_TurnbullInterval intervals[] = {{1, 2, 0, .6}, {3, INFINITY, 0, .4}};
  CHECK_OK(datamunge_stats_plot_turnbull(&b, intervals, 2));
  datamunge_plot_PlotView view = {0};
  datamunge_plot_RPlot_view(rmst, &view);
  CHECK(view.n_series == 5 && view.n_ablines == 1);
  if (view.n_series) {
    const datamunge_plot_DataSeriesView* area = &view.series[0];
    CHECK(area->kind == DATAMUNGE_PLOT_KIND_POLYGON);
    CHECK(area->nx >= 4 && area->x[area->nx - 2] == 2.5 && area->y[area->ny - 2] == 0);
  }
  datamunge_plot_RPlot_view(turnbull, &view);
  CHECK(view.n_series == 3 && view.series[1].kind == DATAMUNGE_PLOT_KIND_POLYGON);
  if (view.n_series == 3) CHECK_NEAR(view.series[1].x[1], 3.3, 1e-15);
  CHECK_STATUS(datamunge_stats_plot_turnbull(&b, NULL, 0), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_turnbull: no intervals");
  datamunge_stats_SurvivalPlotSample invalid = *sample;
  const int three_groups[] = {4, -2, 4, -2, 1, -2};
  invalid.groups = three_groups;
  CHECK_STATUS(datamunge_stats_plot_rmst(&a, &invalid, 2.5, .95), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_rmst: exactly two groups");
  invalid = *sample;
  invalid.label_count = 1;
  CHECK_STATUS(datamunge_stats_plot_rmst(&a, &invalid, 2.5, .95), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_rmst: one label per group");
  datamunge_plot_RPlot_free(rmst);
  datamunge_plot_RPlot_free(turnbull);
}

/** @brief Checks adjusted curves, profile views, AFT median markers and the probability panel. */
static void check_adjusted_models(void) {
  double coef[] = {.4}, ref[] = {0}, t[] = {1, 2}, cumulative[] = {.25, .7};
  const double x[] = {1, -10};
  const datamunge_cvec_f64 rows[] = {{x, 1, 2}};
  const datamunge_text labels[] = {{"treated", 7}};
  const datamunge_stats_SurvivalProfiles profiles = {rows, 1, labels, 1};
  datamunge_stats_CoxBaseline base = {4, 2, t, cumulative};
  const datamunge_stats_CoxCountingFit fit = {.p = 1, .coefficients = coef, .reference = ref,
      .baselines = &base, .n_baselines = 1};
  double log_hazard[] = {-2, -1};
  const datamunge_stats_CoxPHFit ph = {.p = 1, .coefficients = coef, .reference = ref, .n_event_times = 2,
      .event_times = t, .log_baseline_cumulative_hazard = log_hazard};
  double beta[] = {0, .4};
  const datamunge_stats_AftFit aft = {.distribution = DATAMUNGE_STATS_AFT_LOGLOGISTIC,
      .coefficient_count = 2, .coefficients = beta, .scale = 1};
  datamunge_plot_RPlot *cox = NULL, *cox_ph = NULL, *parametric = NULL, *empirical = NULL, *probability = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&cox));
  CHECK_OK(datamunge_plot_RPlot_create(&cox_ph));
  CHECK_OK(datamunge_plot_RPlot_create(&parametric));
  CHECK_OK(datamunge_plot_RPlot_create(&empirical));
  CHECK_OK(datamunge_plot_RPlot_create(&probability));
  datamunge_plot_PlotBuilder a = datamunge_plot_RPlot_builder(cox), b = datamunge_plot_RPlot_builder(cox_ph);
  datamunge_plot_PlotBuilder c = datamunge_plot_RPlot_builder(parametric), d = datamunge_plot_RPlot_builder(empirical);
  datamunge_plot_PlotBuilder e = datamunge_plot_RPlot_builder(probability);
  CHECK_OK(datamunge_stats_plot_adjusted_cox_counting(&a, &fit, &profiles, 1.5, 4));
  CHECK_OK(datamunge_stats_plot_adjusted_cox_ph(&b, &ph, &profiles, 3));
  CHECK_OK(datamunge_stats_plot_adjusted_aft(&c, &aft, &profiles, 3));
  const datamunge_stats_CensoredTime times[] = {{1, 1}, {2, INFINITY}, {3, 3}, {4, 4}};
  const double values[] = {0, 1, 0, 1};
  CHECK_OK(datamunge_stats_plot_aft_check(&d, &e, &aft, times, 4, datamunge_cmat_f64_of(values, 4, 1)));
  datamunge_plot_PlotView view = {0};
  datamunge_plot_RPlot_view(cox, &view);
  CHECK(view.n_series == 1 && view.series[0].nx == 4);
  if (view.n_series && view.series[0].nx == 4) {
    CHECK_NEAR(view.series[0].y[2], exp(-.25 * exp(.4)), 1e-15);
    CHECK_NEAR(view.series[0].x[3], 1.5, 0);
  }
  datamunge_plot_RPlot_view(cox_ph, &view);
  CHECK(view.n_series == 1 && view.series[0].nx == 6);
  if (view.n_series && view.series[0].nx == 6)
    CHECK_NEAR(view.series[0].y[2], exp(-exp(-1.6)), 1e-15);
  datamunge_plot_RPlot_view(parametric, &view);
  CHECK(view.n_series == 2);
  if (view.n_series == 2) CHECK_NEAR(view.series[1].x[0], exp(.4), 1e-15);
  datamunge_plot_RPlot_view(empirical, &view);
  CHECK(layer(&view, DATAMUNGE_PLOT_KIND_LINE, "log-logistic error survival") != NULL);
  datamunge_plot_RPlot_view(probability, &view);
  CHECK(view.n_series == 2);
  CHECK_NEAR(view.settings->aspect, 1, 0);
  CHECK_STATUS(datamunge_stats_plot_adjusted_cox_counting(&a, &fit, &profiles, 3, -1),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_adjusted_survival: unknown stratum");
  datamunge_plot_RPlot_free(cox);
  datamunge_plot_RPlot_free(cox_ph);
  datamunge_plot_RPlot_free(parametric);
  datamunge_plot_RPlot_free(empirical);
  datamunge_plot_RPlot_free(probability);
}

/** @brief Checks calibration and Brier panels with stable ties and strided time inputs. */
static void check_survival_accuracy(void) {
  const datamunge_stats_SurvivalObservation data[] = {{1, true}, {2, true}, {3, false}, {4, false}};
  const double predictions[] = {.6, .6, .6, .6}, t[] = {1, -1, 2};
  const double model[] = {.8, .3, .9, .4, .9, .7, .9, .9};
  const datamunge_cmat_f64 models[] = {datamunge_cmat_f64_of(model, 4, 2)};
  const datamunge_text labels[] = {{"fit", 3}};
  const datamunge_cvec_f64 times = {t, 2, 2};
  datamunge_plot_RPlot *calibration = NULL, *brier = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&calibration));
  CHECK_OK(datamunge_plot_RPlot_create(&brier));
  datamunge_plot_PlotBuilder a = datamunge_plot_RPlot_builder(calibration), b = datamunge_plot_RPlot_builder(brier);
  CHECK_OK(datamunge_stats_plot_survival_calibration(&a, data, 4, datamunge_cvec_f64_of(predictions, 4), 2, 2));
  CHECK_OK(datamunge_stats_plot_prediction_error(&b, data, 4, models, 1, labels, 1, times));
  datamunge_plot_PlotView view = {0};
  datamunge_plot_RPlot_view(calibration, &view);
  const datamunge_plot_DataSeriesView* marks = layer(&view, DATAMUNGE_PLOT_KIND_SCATTER, "Kaplan–Meier by group");
  CHECK(marks && marks->ny == 2);
  if (marks && marks->ny == 2) {
    CHECK_NEAR(marks->y[0], 0, 0);
    CHECK_NEAR(marks->y[1], 1, 0);
  }
  datamunge_plot_RPlot_view(brier, &view);
  CHECK(view.n_series == 2 && view.series[1].nx == 2);
  if (view.n_series == 2 && view.series[1].nx == 2) CHECK_NEAR(view.series[1].x[1], 2, 0);
  CHECK(strstr(view.subtitle.data, "fit skill") != NULL);
  datamunge_plot_RPlot_free(calibration);
  datamunge_plot_RPlot_free(brier);
}

/** @brief Provides the requested preallocated native test panel. */
static datamunge_status survival_panel(void* context, size_t index, datamunge_plot_PlotBuilder* out) {
  if (index >= 2) return DATAMUNGE_INVALID_ARGUMENT;
  datamunge_plot_RPlot** scenes = context;
  *out = datamunge_plot_RPlot_builder(scenes[index]);
  return DATAMUNGE_OK;
}

/** @brief Checks stacked and overlaid incidence along with state-diagram node and edge counts. */
static void check_multistate_plots(void) {
  const datamunge_stats_CompetingRiskObservation data[] = {
    {1, 1}, {2, 2}, {3, 0}, {5, 2}, {1.1, 2}, {2.2, 1}, {3.5, 1}, {5.2, 0}
  };
  const int groups[] = {5, 5, 5, 5, -4, -4, -4, -4};
  const datamunge_text causes[] = {{"relapse", 7}, {"death", 5}};
  datamunge_plot_RPlot *panels[2] = {NULL, NULL}, *states = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&panels[0]));
  CHECK_OK(datamunge_plot_RPlot_create(&panels[1]));
  CHECK_OK(datamunge_plot_RPlot_create(&states));
  datamunge_plot_SmallMultipleGrid grid = {0};
  CHECK_OK(datamunge_stats_plot_cumulative_incidence(data, 8, groups, 8, causes, 2, NULL, 0,
      false, survival_panel, panels, &grid));
  CHECK(grid.rows == 1 && grid.columns == 2 && grid.width == 1120 && grid.height == 460);
  datamunge_plot_PlotView view = {0};
  datamunge_plot_RPlot_view(panels[0], &view);
  CHECK(view.n_series == 2 && layer(&view, DATAMUNGE_PLOT_KIND_LINE, "Group -4") != NULL);
  CHECK(strstr(view.subtitle.data, "Gray's test") != NULL);
  CHECK_OK(datamunge_stats_plot_cumulative_incidence(data, 8, groups, 8, causes, 2, NULL, 0,
      true, survival_panel, panels, &grid));
  datamunge_plot_RPlot_view(panels[0], &view);
  CHECK(view.n_legend == 3 && view.n_series == 5);

  const double time[] = {1, 2}, initial[] = {1, 0}, p[] = {.6, .4, .3, .7};
  const datamunge_text names[] = {{"Well", 4}, {"Ill", 3}};
  datamunge_plot_PlotBuilder occupation = datamunge_plot_RPlot_builder(states);
  CHECK_OK(datamunge_stats_plot_state_occupation(&occupation, datamunge_cvec_f64_of(time, 2),
      datamunge_cvec_f64_of(initial, 2), datamunge_cmat_f64_of(p, 2, 2), names, 2));
  datamunge_plot_RPlot_view(states, &view);
  CHECK(view.n_series == 2 && view.n_legend == 2);
  if (view.n_series == 2) CHECK_NEAR(view.series[1].y[4], 1, 1e-15);

  const datamunge_stats_MultiStateRecord moves[] = {{0, 1, 0, 1, 0}, {0, 2, 0, 1, 1}, {1, 3, 1, 1, 0}};
  const datamunge_plot_DiagramPoint position[] = {{0, 0}, {5, 0}};
  datamunge_plot_Diagram* diagram = NULL;
  CHECK_OK(datamunge_stats_plot_multistate_diagram(moves, 3, names, 2, position, 2, &diagram));
  CHECK(diagram != NULL && datamunge_plot_Diagram_item_count(diagram) > 4);
  datamunge_plot_Diagram_free(diagram);
  datamunge_plot_RPlot_free(panels[0]);
  datamunge_plot_RPlot_free(panels[1]);
  datamunge_plot_RPlot_free(states);
}

/** @brief Checks tied marker thresholds and subject selection in the recurrent-event chart. */
static void check_roc_and_recurrences(void) {
  const datamunge_stats_SurvivalObservation obs[] = {{1, true}, {2, true}, {3, false}, {4, true}};
  const double marker[] = {3, 3, 2, 1}, times[] = {1, 2};
  const datamunge_cvec_f64 t = datamunge_cvec_f64_of(times, 2);
  datamunge_plot_RPlot *roc = NULL, *auc = NULL, *events = NULL, *mean = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&roc));
  CHECK_OK(datamunge_plot_RPlot_create(&auc));
  CHECK_OK(datamunge_plot_RPlot_create(&events));
  CHECK_OK(datamunge_plot_RPlot_create(&mean));
  datamunge_plot_PlotBuilder a = datamunge_plot_RPlot_builder(roc), b = datamunge_plot_RPlot_builder(auc);
  datamunge_plot_PlotBuilder c = datamunge_plot_RPlot_builder(events), d = datamunge_plot_RPlot_builder(mean);
  CHECK_OK(datamunge_stats_plot_time_dependent_roc(&a, &b, obs, 4, datamunge_cvec_f64_of(marker, 4), t, t));
  datamunge_plot_PlotView view = {0};
  datamunge_plot_RPlot_view(auc, &view);
  CHECK(view.n_series == 3 && view.n_ablines == 1);
  if (view.n_series == 3) {
    CHECK_NEAR(view.series[1].y[0], 5.0 / 6, 1e-15);
    CHECK_NEAR(view.series[2].y[0], 1, 0);
  }
  const datamunge_stats_CountingRecord records[] = {
    {1, 3, false}, {0, 1, true}, {0, 2, true}, {2, 4, false}, {0, 3, false}
  };
  const int ids[] = {5, 5, -2, -2, 11};
  const int groups[] = {1, 1, -1, -1, 1};
  CHECK_OK(datamunge_stats_plot_recurrent_events(&c, &d, records, 5, ids, 5, groups, 5, NULL, 0, 1));
  datamunge_plot_RPlot_view(events, &view);
  CHECK(strstr(view.subtitle.data, "1 of 3 subjects") != NULL);
  const datamunge_plot_DataSeriesView* dots = layer(&view, DATAMUNGE_PLOT_KIND_SCATTER, "Group -1");
  CHECK(dots && dots->nx == 1);
  if (dots && dots->nx) CHECK_NEAR(dots->x[0], 2, 0);
  datamunge_plot_RPlot_view(mean, &view);
  CHECK(view.n_series == 4);
  datamunge_plot_RPlot_free(roc);
  datamunge_plot_RPlot_free(auc);
  datamunge_plot_RPlot_free(events);
  datamunge_plot_RPlot_free(mean);
}

int main(void) {
  const datamunge_stats_SurvivalObservation data[] = {
    {5, true}, {1, true}, {3, false}, {2, false}, {2, true}, {4, true}
  };
  const int groups[] = {4, -2, 4, -2, 4, -2};
  const datamunge_text names[] = {{"first", 5}, {"second", 6}};
  const datamunge_stats_SurvivalPlotSample sample = {data, 6, groups, 6, names, 2};
  const double at[] = {0, -9, 2, -9, 5};
  const datamunge_stats_SurvivalCurveOptions options = {.confidence = .9, .risk_times = {at, 3, 2},
      .medians = true, .log_rank = true};
  datamunge_plot_RPlot *scene = NULL, *hazard = NULL, *loglog = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&scene));
  CHECK_OK(datamunge_plot_RPlot_create(&hazard));
  CHECK_OK(datamunge_plot_RPlot_create(&loglog));
  datamunge_plot_PlotBuilder a = datamunge_plot_RPlot_builder(scene);
  datamunge_plot_PlotBuilder b = datamunge_plot_RPlot_builder(hazard);
  datamunge_plot_PlotBuilder c = datamunge_plot_RPlot_builder(loglog);
  CHECK_OK(datamunge_stats_plot_survival_curves(&a, &sample, &options));
  datamunge_plot_PlotView view = {0};
  datamunge_plot_RPlot_view(scene, &view);
  CHECK(view.n_x_tick_positions == 3);
  if (view.n_x_tick_positions == 3) CHECK_NEAR(view.x_tick_positions[1], 2, 0);
  CHECK(strstr(view.subtitle.data, "log-rank χ²") != NULL);
  const datamunge_plot_DataSeriesView* km = layer(&view, DATAMUNGE_PLOT_KIND_LINE, "first");
  const datamunge_plot_DataSeriesView* risk = layer(&view, DATAMUNGE_PLOT_KIND_TEXT, "3");
  CHECK(km && km->nx == 8);
  if (km && km->ny >= 3) CHECK_NEAR(km->y[2], 2.0 / 3.0, 1e-15);
  CHECK(risk && risk->nx == 1);
  if (risk && risk->nx) CHECK_NEAR(risk->x[0], 0, 0);

  CHECK_OK(datamunge_stats_plot_cumulative_hazard(&b, &c, &sample, .9));
  datamunge_plot_RPlot_view(hazard, &view);
  const datamunge_plot_DataSeriesView* na = layer(&view, DATAMUNGE_PLOT_KIND_LINE, "second");
  CHECK(na && na->nx == 8);
  if (na && na->ny >= 3) CHECK_NEAR(na->y[2], 1.0 / 3.0, 1e-15);
  datamunge_plot_RPlot_view(loglog, &view);
  const datamunge_plot_DataSeriesView* log_line = layer(&view, DATAMUNGE_PLOT_KIND_LINE, "first");
  CHECK(log_line && log_line->nx == 3);
  datamunge_stats_SurvivalPlotSample invalid = sample;
  invalid.group_count = 5;
  CHECK_STATUS(datamunge_stats_plot_survival_curves(&a, &invalid, NULL), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_survival_curves: one group per observation");
  datamunge_plot_RPlot_free(scene);
  datamunge_plot_RPlot_free(hazard);
  datamunge_plot_RPlot_free(loglog);
  check_hazard_ratios();
  check_cox_panels();
  check_rmst_turnbull(&sample);
  check_adjusted_models();
  check_survival_accuracy();
  check_multistate_plots();
  check_roc_and_recurrences();
  return check_finish();
}
