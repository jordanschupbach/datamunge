/** @file regression_plots_test.c
 *  @brief Native regression metrics, interval callbacks and plot regression tests.
 */
#include "../check.h"

#include <datamunge/stats/regression_plots.h>

/** @brief Checks finite-pair summaries, tied REC steps and result clear. */
static void summaries(void) {
  const double rows[] = {1, 1, 2, 3, 3, 5, NAN, 4};
  const datamunge_cvec_f64 observed = {rows, 4, 2}, predicted = {rows + 1, 4, 2};
  datamunge_stats_RegressionSummary s = {0};
  CHECK_OK(datamunge_stats_regression_summary(observed, predicted, &s));
  CHECK(s.n == 3);
  CHECK_NEAR(s.rmse, sqrt(5.0 / 3), 1e-15);
  CHECK(s.mae == 1 && s.bias == -1 && s.r2 == -1.5);
  CHECK_STATUS(datamunge_stats_regression_summary((datamunge_cvec_f64){0}, predicted, &s), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "regression_summary: lengths differ");
  const double tied[] = {1, 1, 1, 1};
  datamunge_stats_RecCurve curve = {0};
  CHECK_OK(datamunge_stats_rec_curve(observed, datamunge_cvec_f64_of(tied, 4), true, &curve));
  CHECK(curve.count == 3);
  if (curve.count == 3) {
    CHECK(curve.tolerance[0] == 0 && curve.tolerance[1] == 1 && curve.tolerance[2] == 4);
    CHECK(curve.accuracy[0] == 1.0 / 3 && curve.accuracy[1] == 2.0 / 3 && curve.accuracy[2] == 1);
    CHECK_NEAR(curve.area_over, 5.0 / 3, 1e-15);
  }
  datamunge_stats_RecCurve_clear(&curve);
  datamunge_stats_RecCurve_clear(&curve);
  CHECK(curve.tolerance == NULL && curve.accuracy == NULL && curve.count == 0);
}

/** @brief Fixture tracking the nominal calls and owning the bound arrays. */
typedef struct IntervalState {
  double calls[8]; /**< Visited levels. */
  size_t count;    /**< Number of calls. */
  bool fail;       /**< Inject an error after the first successful interval. */
  double bounds[6]; /**< Interleaved lower and upper bounds. */
} IntervalState;

/** @brief Returns strided intervals or injects an error on the second call. */
static datamunge_status bounds(void* context, double level, datamunge_cvec_f64* lower, datamunge_cvec_f64* upper) {
  IntervalState* state = context;
  state->calls[state->count++] = level;
  if (state->fail && state->count == 2) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "interval provider failure");
  *lower = (datamunge_cvec_f64){state->bounds, 3, 2};
  *upper = (datamunge_cvec_f64){state->bounds + 1, 3, 2};
  return DATAMUNGE_OK;
}

/** @brief Checks inclusive coverage, interval widths and callback error propagation. */
static void intervals(void) {
  const double raw[] = {0, 3, NAN}, nominal[] = {.95, .5, .95}, invalid[] = {.8, 1, .7};
  const datamunge_cvec_f64 observed = datamunge_cvec_f64_of(raw, 3);
  IntervalState state = {.bounds = {0, 2, -1, 2, NAN, NAN}};
  datamunge_stats_CoverageCurve curve = {0};
  CHECK_OK(datamunge_stats_coverage_curve(observed, bounds, &state, (datamunge_cvec_f64){nominal + 2, 3, -1}, &curve));
  CHECK(curve.count == 3 && state.count == 3);
  CHECK(state.calls[0] == .95 && state.calls[1] == .5 && state.calls[2] == .95);
  if (curve.count == 3) {
    CHECK(curve.observed[0] == .5 && curve.mean_width[0] == 2.5);
    CHECK_NEAR(curve.lower[0], .09453120573423074, 1e-15);
    CHECK_NEAR(curve.upper[0], .9054687942657693, 1e-15);
  }
  datamunge_stats_CoverageCurve_clear(&curve);
  CHECK(curve.nominal == NULL && curve.mean_width == NULL && curve.count == 0);
  state.count = 0;
  CHECK_STATUS(datamunge_stats_coverage_curve(observed, bounds, &state, datamunge_cvec_f64_of(invalid, 3), &curve),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK(state.count == 1 && state.calls[0] == .8);
  state.count = 0;
  state.fail = true;
  CHECK_STATUS(datamunge_stats_coverage_curve(observed, bounds, &state, (datamunge_cvec_f64){0}, &curve),
      DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "interval provider failure");
  CHECK(state.count == 2 && state.calls[0] == .5 && state.calls[1] == .6 && curve.count == 0);

  const double m[] = {10, 20}, sd = 2;
  double values[4];
  CHECK_OK(datamunge_stats_normal_intervals(datamunge_cvec_f64_of(m, 2), (datamunge_cvec_f64){&sd, 2, 0},
      .95, (datamunge_vec_f64){values, 2, 2}, (datamunge_vec_f64){values + 1, 2, 2}));
  CHECK_NEAR(values[0], 10 - 2 * 1.959963984540054, 1e-12);
  CHECK_NEAR(values[1], 10 + 2 * 1.959963984540054, 1e-12);
  CHECK_NEAR(values[3], 20 + 2 * 1.959963984540054, 1e-12);
}

/** @brief Tests finite residual layers, labels, reference lines and grid sizing. */
static void residual_plots(void) {
  const double o[] = {1, 2, 3, 4, NAN}, p[] = {1, 2, 3, 6, 8};
  const datamunge_cvec_f64 observed = datamunge_cvec_f64_of(o, 5), predicted = datamunge_cvec_f64_of(p, 5);
  datamunge_plot_RPlot* plot = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  if (!plot) return;
  datamunge_plot_PlotBuilder builder = datamunge_plot_RPlot_builder(plot);
  CHECK_OK(datamunge_stats_plot_predicted_vs_actual(&builder, observed, predicted, NULL));
  datamunge_plot_PlotView scene;
  datamunge_plot_RPlot_view(plot, &scene);
  CHECK_STR(scene.subtitle.data, "R² = 0.200, RMSE = 1");
  CHECK(scene.n_series == 2 && scene.series[0].nx == 4 && scene.series[1].x[0] == scene.series[1].y[0]);
  datamunge_stats_RegressionPlotOptions opts = datamunge_stats_RegressionPlotOptions_default();
  opts.smooth = false;
  CHECK_OK(datamunge_stats_plot_residuals_vs_fitted(&builder, observed, predicted, &opts));
  CHECK_OK(datamunge_stats_plot_residuals_vs_predictor(&builder, predicted, observed, datamunge_text_n("x\0y", 3)));
  datamunge_plot_RPlot_view(plot, &scene);
  CHECK(scene.n_series == 5 && scene.n_ablines == 2);
  CHECK(scene.x_label.size == 3 && memcmp(scene.x_label.data, "x\0y", 3) == 0);
  if (scene.n_series == 5) {
    CHECK_STR(scene.series[2].label.data, "residuals");
    CHECK(scene.series[2].y[3] == -2);
    CHECK_STR(scene.series[4].label.data, "lowess");
  }
  const double e[] = {-2, 0, 0, 2, INFINITY};
  CHECK_OK(datamunge_stats_plot_residual_distribution(&builder, datamunge_cvec_f64_of(e, 5), 0));
  datamunge_plot_RPlot_view(plot, &scene);
  CHECK_CONTAINS(scene.subtitle.data, "skewness 0.00");
  CHECK(scene.n_series > 7);
  if (scene.n_series > 7) CHECK_STR(scene.series[scene.n_series - 2].label.data, "kernel density");
  datamunge_plot_RPlot_free(plot);

  size_t rows, columns;
  int width, height;
  CHECK_OK(datamunge_stats_residuals_by_predictor_shape(5, 5, 2, &rows, &columns, &width, &height));
  CHECK(rows == 3 && columns == 2 && width == 760 && height == 960);
  CHECK_STATUS(datamunge_stats_residuals_by_predictor_shape(0, 0, 0, &rows, &columns, &width, &height),
      DATAMUNGE_INVALID_ARGUMENT);
}

/** @brief Fixture verifying callback order and immediate failure propagation. */
typedef struct SurfaceState {
  size_t count;    /**< Grid points visited so far. */
  size_t stop;     /**< If nonzero, fail on this one-based call. */
} SurfaceState;

/** @brief Supplies a simple surface and checks grid traversal. */
static datamunge_status surface(void* context, double x, double y, double* out) {
  SurfaceState* state = context;
  const size_t index = state->count++;
  CHECK(x == (double)(index / 4) / 3 && y == (double)(index % 4) / 3);
  if (state->stop && state->count == state->stop)
    return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "surface provider failure");
  *out = x * y;
  return DATAMUNGE_OK;
}

/** @brief Checks REC and coverage layers, tied ranks, ribbons and surface colors. */
static void comparison_plots(void) {
  const double o[] = {0, 5, 1}, p[] = {0, 0, 2}, lo[] = {-1, 0, 0}, hi[] = {1, 2, 3};
  const datamunge_cvec_f64 observed = datamunge_cvec_f64_of(o, 3), predicted = datamunge_cvec_f64_of(p, 3);
  const datamunge_cvec_f64 lower = datamunge_cvec_f64_of(lo, 3), upper = datamunge_cvec_f64_of(hi, 3);
  datamunge_plot_RPlot* plot = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  if (!plot) return;
  datamunge_plot_PlotBuilder builder = datamunge_plot_RPlot_builder(plot);
  CHECK_OK(datamunge_stats_plot_prediction_intervals(&builder, observed, predicted, lower, upper));
  datamunge_plot_PlotView scene;
  datamunge_plot_RPlot_view(plot, &scene);
  CHECK_STR(scene.subtitle.data, "2 of 3 inside (66.7%)");
  CHECK(scene.n_series >= 4);
  if (scene.n_series >= 4) {
    CHECK_STR(scene.series[scene.n_series - 1].label.data, "outside");
    CHECK(scene.series[scene.n_series - 1].x[0] == 2);
  }
  CHECK_OK(datamunge_stats_plot_rec(&builder, observed, &predicted, 1, NULL, 0, true));
  datamunge_plot_RPlot_view(plot, &scene);
  CHECK(scene.n_legend == 2);
  if (scene.n_legend == 2) CHECK_CONTAINS(scene.legend_labels[1].data, "mean only: AOC ");

  const double calib[] = {.6, .4, .3, .5, .8, .9, .7, 1};
  const datamunge_stats_CoverageView curve = {{calib, 2, 4}, {calib + 1, 2, 4}, {calib + 2, 2, 4}, {calib + 3, 2, 4}};
  CHECK_OK(datamunge_stats_plot_coverage(&builder, &curve, 1, NULL, 0));
  datamunge_plot_RPlot_view(plot, &scene);
  CHECK_STR(scene.title.data, "Prediction-interval coverage");

  const double grid_interleaved[] = {0, 1, 1, 1, 2, 2};
  const datamunge_stats_FitBands bands = {
      .x = {grid_interleaved, 3, 2}, .fit = {grid_interleaved + 1, 3, 2}, .prediction_lower = lower, .prediction_upper = upper};
  CHECK_OK(datamunge_stats_plot_fit_bands(&builder, predicted, observed, &bands, datamunge_text_of("x"), datamunge_text_of("y")));
  datamunge_plot_RPlot_view(plot, &scene);
  CHECK_STR(scene.subtitle.data, "2 of 3 observations inside the prediction band");
  const double box[] = {0, 1, 0, 1};
  const datamunge_cvec_f64 xyz = {grid_interleaved, 2, 2};
  SurfaceState state = {0};
  CHECK_OK(datamunge_stats_plot_fitted_surface(&builder, surface, &state, box, xyz, xyz, xyz, 1));
  CHECK(state.count == 16);
  datamunge_plot_RPlot_view(plot, &scene);
  CHECK_STR(scene.title.data, "Fitted surface");
  CHECK(scene.n_series > 0 && scene.series[scene.n_series - 1].n_point_colors == 2);
  state = (SurfaceState){.stop = 6};
  CHECK_STATUS(datamunge_stats_plot_fitted_surface(&builder, surface, &state, box, xyz, xyz, xyz, 4), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "surface provider failure");
  CHECK(state.count == 6);
  CHECK_STATUS(datamunge_stats_plot_fitted_surface(&builder, surface, &state, box, xyz, xyz, xyz, SIZE_MAX), DATAMUNGE_LENGTH_ERROR);
  datamunge_plot_RPlot_free(plot);
}

int main(void) {
  summaries();
  intervals();
  residual_plots();
  comparison_plots();
  return check_finish();
}
