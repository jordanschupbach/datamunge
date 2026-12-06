/** @file kernel_regression_test.c
 *  @brief Native kernel weights, fit ownership, bandwidth selection and query diagnostic checks.
 */
#include "../check.h"

#include <datamunge/stats/kernel_regression.h>

/** @brief Traces the evaluation order and exercises missing and nonfinite coordinates. */
typedef struct Query {
  size_t calls; /**< Number of requested coordinates. */
  bool fail;    /**< Request a callback error at row two. */
} Query;

/** @brief Returns boundary, unsupported, missing and nonfinite query rows. */
static datamunge_status feature(void* context, size_t row, size_t column, double* x, bool* present) {
  Query* query = context;
  CHECK(column == 0 && query->calls++ == row);
  *present = row != 2;
  if (query->fail && row == 2) return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "query failed");
  const double values[] = {1, 15, 0, INFINITY};
  if (*present) *x = values[row];
  return DATAMUNGE_OK;
}

/** @brief Validates inclusive boundaries, coverage-matched scoring and strided weight output. */
static void uniform_and_missing(void) {
  double raw[] = {0, 0, 1, 2, 2, 4, 10, 100};
  const datamunge_cmat_f64 x = {raw, 4, 1, 2, 1};
  const datamunge_cvec_f64 y = {raw + 1, 4, 2};
  datamunge_stats_KernelRegressionOptions opts = datamunge_stats_KernelRegressionOptions_default();
  opts.bandwidth = 1;
  opts.kernel = DATAMUNGE_STATS_KERNEL_REGRESSION_UNIFORM;
  opts.standardize = false;
  datamunge_stats_KernelRegression* m = NULL;
  CHECK_OK(datamunge_stats_KernelRegression_create(x, y, &opts, &m));
  if (!m) return;
  raw[0] = raw[1] = NAN;
  const datamunge_stats_KernelRegressionView fit = datamunge_stats_KernelRegression_view(m);
  CHECK(fit.bandwidth == 1 && !fit.selected && fit.observations == 4 && fit.predictors == 1);
  CHECK(fit.feature_mean.data[0] == 0 && fit.feature_scale.data[0] == 1 && fit.observed.data[0] == 0);
  CHECK(fit.fitted.data[0] == 2 && fit.full_fitted.data[0] == 1);
  CHECK(fit.fitted.data[2] == 2 && isnan(fit.fitted.data[3]));
  CHECK(fit.leverage.data[0] == .5 && fit.leverage.data[3] == 1);
  CHECK(fit.effective_n.data[0] == 2 && fit.loo_effective_n.data[0] == 1);
  CHECK(fit.bandwidth_grid.size == 0 && fit.cv_mse.size == 0);
  double residual[4];
  CHECK_OK(datamunge_stats_KernelRegression_training_residuals(m, datamunge_vec_f64_of(residual, 4)));
  CHECK(residual[0] == -2 && residual[2] == 2 && isnan(residual[3]));
  datamunge_stats_KernelRegressionBandwidthDiagnostic cv;
  CHECK_OK(datamunge_stats_KernelRegression_bandwidth_diagnostics(m, &cv, 1));
  CHECK(cv.loo_n == 3 && cv.coverage == .75 && isinf(cv.objective_mse) && cv.selected && !cv.eligible);
  const datamunge_stats_KernelRegressionSummary metrics = datamunge_stats_KernelRegression_summary(m);
  CHECK(metrics.loo.n == 3 && metrics.full.n == 4 && !metrics.search_boundary);
  CHECK_NEAR(metrics.loo.rmse, sqrt(8.0 / 3), 1e-15);
  CHECK(metrics.loo.r2 == 0);
  CHECK(datamunge_stats_KernelRegression_training_errors(m, true).rmse == metrics.loo.rmse);
  CHECK_NEAR(metrics.effective_df, 7.0 / 3, 1e-15);

  Query queries = {0};
  datamunge_stats_KernelRegressionPrediction result[4];
  double weights[16];
  CHECK_OK(datamunge_stats_KernelRegression_predict_rows(m, 4, feature, &queries, result,
      (datamunge_mat_f64){weights + 12, 4, 4, -4, 1}));
  CHECK(queries.calls == 4);
  CHECK(result[0].state == DATAMUNGE_STATS_KERNEL_REGRESSION_OK && result[0].prediction == 2);
  CHECK(result[0].positive_weights == 3 && result[0].effective_n == 3);
  CHECK_NEAR(weights[12], 1.0 / 3, 1e-16);
  CHECK(weights[15] == 0);
  CHECK(result[1].state == DATAMUNGE_STATS_KERNEL_REGRESSION_NO_SUPPORT && isnan(result[1].prediction));
  CHECK(result[1].nearest_distance == 5 && isnan(weights[8]));
  CHECK(!signbit(result[1].prediction) && !signbit(weights[8]));
  CHECK(result[2].state == DATAMUNGE_STATS_KERNEL_REGRESSION_MISSING_PREDICTOR);
  CHECK(result[3].state == DATAMUNGE_STATS_KERNEL_REGRESSION_NONFINITE_PREDICTOR);
  CHECK(isnan(result[2].nearest_distance) && isnan(result[3].nearest_distance) && isnan(weights[0]));
  queries = (Query){.fail = true};
  CHECK_STATUS(datamunge_stats_KernelRegression_predict_rows(m, 4, feature, &queries, NULL, (datamunge_mat_f64){0}),
      DATAMUNGE_RUNTIME_ERROR);
  CHECK(queries.calls == 3);
  CHECK_STR(datamunge_last_error(), "query failed");

  CHECK_OK(datamunge_stats_KernelRegression_smoothing_matrix(m, datamunge_mat_f64_of(weights, 4, 4)));
  CHECK(weights[0] == .5 && weights[1] == .5 && weights[3] == 0 && weights[15] == 1);
  const double held_out[] = {2, 3, 5, 10}, predicted[] = {1, NAN, 4, 9};
  datamunge_stats_KernelRegressionErrors errors;
  CHECK_OK(datamunge_stats_KernelRegression_score(m, datamunge_cvec_f64_of(held_out, 4),
      datamunge_cvec_f64_of(predicted, 4), &errors));
  CHECK(errors.n == 3 && errors.coverage == .75 && errors.rmse == 1 && errors.mae == 1);
  CHECK_NEAR(errors.baseline_rmse, sqrt((24.5 * 24.5 + 21.5 * 21.5 + 16.5 * 16.5) / 3), 1e-14);
  datamunge_stats_KernelRegression_free(m);
}

/** @brief Confirms the compact boundary rules and Gaussian's relative weights at extreme distances. */
static void radial_weights(void) {
  const double x[] = {0, 1, 2}, y[] = {0, 2, 4}, q[] = {1, 1e140};
  datamunge_stats_KernelRegressionOptions opts = datamunge_stats_KernelRegressionOptions_default();
  opts.bandwidth = 1;
  opts.standardize = false;
  const datamunge_stats_KernelRegressionKernel kernels[] = {DATAMUNGE_STATS_KERNEL_REGRESSION_TRIANGULAR,
      DATAMUNGE_STATS_KERNEL_REGRESSION_EPANECHNIKOV, DATAMUNGE_STATS_KERNEL_REGRESSION_GAUSSIAN};
  for (size_t i = 0; i < 3; ++i) {
    opts.kernel = kernels[i];
    datamunge_stats_KernelRegression* m = NULL;
    CHECK_OK(datamunge_stats_KernelRegression_create(datamunge_cmat_f64_of(x, 3, 1), datamunge_cvec_f64_of(y, 3),
        &opts, &m));
    if (!m) continue;
    datamunge_stats_KernelRegressionPrediction fit[2];
    double weights[6];
    CHECK_OK(datamunge_stats_KernelRegression_predict(m, datamunge_cmat_f64_of(q, 2, 1),
        fit, datamunge_mat_f64_of(weights, 2, 3)));
    CHECK(fit[0].prediction == 2);
    if (i < 2) {
      CHECK(weights[0] == 0 && weights[1] == 1 && weights[2] == 0);
      CHECK(isnan(fit[1].prediction));
    } else {
      CHECK(fit[0].positive_weights == 3 && fit[1].positive_weights == 1 && fit[1].prediction == 4);
      CHECK_NEAR(weights[0], exp(-.5) / (1 + 2 * exp(-.5)), 1e-16);
    }
    datamunge_stats_KernelRegression_free(m);
  }
}

/** @brief Checks cross-validation ordering and gapped diagnostic rendering. */
static void cross_validation_and_plots(void) {
  const double x[] = {0, 1, 2}, y[] = {2, 2, 2}, grid[] = {3, .01, 2, 3};
  datamunge_stats_KernelRegressionOptions opts = datamunge_stats_KernelRegressionOptions_default();
  opts.kernel = DATAMUNGE_STATS_KERNEL_REGRESSION_UNIFORM;
  opts.standardize = false;
  opts.bandwidth_candidates = datamunge_cvec_f64_of(grid, 4);
  datamunge_stats_KernelRegression* m = NULL;
  CHECK_OK(datamunge_stats_KernelRegression_create(datamunge_cmat_f64_of(x, 3, 1), datamunge_cvec_f64_of(y, 3),
      &opts, &m));
  if (!m) return;
  const datamunge_stats_KernelRegressionView view = datamunge_stats_KernelRegression_view(m);
  CHECK(view.selected && view.bandwidth == 3 && view.bandwidth_grid.size == 4);
  CHECK(view.cv_mse.data[0] == 0 && isinf(view.cv_mse.data[1]) && view.cv_mse.data[2] == 0);
  datamunge_stats_KernelRegressionBandwidthDiagnostic selection[4];
  CHECK_OK(datamunge_stats_KernelRegression_bandwidth_diagnostics(m, selection, 4));
  CHECK(selection[0].selected && !selection[3].selected && selection[0].eligible && selection[0].loo_n == 3);
  CHECK(!selection[1].eligible && selection[1].loo_n == 0 && isnan(selection[1].conditional_mse));
  CHECK(datamunge_stats_KernelRegression_summary(m).search_boundary);
  double fit_grid[3];
  CHECK_OK(datamunge_stats_KernelRegression_fit_grid(m, datamunge_vec_f64_of(fit_grid, 3)));
  CHECK(fit_grid[0] == -.1 && fit_grid[1] == 1 && fit_grid[2] == 2.1);
  datamunge_plot_RPlot* plot = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  if (plot) {
    datamunge_plot_PlotBuilder builder = datamunge_plot_RPlot_builder(plot);
    CHECK_OK(datamunge_stats_KernelRegression_plot_cv_curve(m, &builder));
    CHECK_OK(datamunge_stats_KernelRegression_plot_residuals_vs_fitted(m, &builder));
    CHECK_OK(datamunge_stats_KernelRegression_plot_predicted_vs_actual(m, &builder));
    const double interrupted[] = {2, NAN, 2};
    CHECK_OK(datamunge_stats_KernelRegression_plot_fit(&builder, x, y, 3, x, interrupted, 3,
        datamunge_text_of("x"), datamunge_text_of("y")));
    datamunge_plot_PlotView scene;
    datamunge_plot_RPlot_view(plot, &scene);
    CHECK(scene.n_series == 8 && scene.n_ablines == 1);
    CHECK_STR(scene.title.data, "Kernel Regression Fit");
    if (scene.n_series >= 2) CHECK(scene.series[scene.n_series - 1].nx == 1);
    datamunge_plot_RPlot_free(plot);
  }
  datamunge_stats_KernelRegression_free(m);
  m = NULL;
  opts.bandwidth_candidates = datamunge_cvec_f64_of(grid + 1, 1);
  CHECK_STATUS(datamunge_stats_KernelRegression_create(datamunge_cmat_f64_of(x, 3, 1), datamunge_cvec_f64_of(y, 3),
      &opts, &m), DATAMUNGE_RUNTIME_ERROR);
  CHECK_CONTAINS(datamunge_last_error(), "no bandwidth has complete finite leave-one-out coverage");
  CHECK(m == NULL);
  datamunge_stats_KernelRegression_free(m);
}

int main(void) {
  uniform_and_missing();
  radial_weights();
  cross_validation_and_plots();
  return check_finish();
}
