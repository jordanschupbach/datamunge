/** @file kernel_ridge_regression_test.c
 *  @brief Native spectral fits, weighted predictions, fold validation and fixtures.
 */
#include "../check.h"

#include <datamunge/stats/kernel_ridge_regression.h>

/** @brief Controls for the analytical two-point RBF example. */
static datamunge_stats_KernelRidgeRegressionOptions exact_options(void) {
  datamunge_stats_KernelRidgeRegressionOptions o = datamunge_stats_KernelRidgeRegressionOptions_default();
  o.lambda = .5;
  o.gamma = log(2.);
  o.standardize = false;
  return o;
}

/** @brief Checks the analytical centered RBF fit and full versus deletion prediction. */
static void exact_fit(void) {
  double raw[] = {1, 2, 0, 0};
  const datamunge_cmat_f64 x = {raw + 2, 2, 1, -2, 1};
  const datamunge_cvec_f64 y = {raw + 3, 2, -2};
  const datamunge_stats_KernelRidgeRegressionOptions o = exact_options();
  datamunge_stats_KernelRidgeRegression* m = NULL;
  CHECK_OK(datamunge_stats_KernelRidgeRegression_create(x, y, &o, &m));
  if (!m) return;
  raw[0] = NAN;
  const datamunge_stats_KernelRidgeRegressionView fit = datamunge_stats_KernelRidgeRegression_view(m);
  CHECK(fit.observations == 2 && fit.predictors == 1 && fit.rank == 1);
  CHECK(!fit.lambda_selected && !fit.gamma_selected && fit.lambda_grid.size == 0);
  CHECK(fit.candidate_count == 1 && fit.best_candidate == 0);
  CHECK_NEAR(datamunge_cmat_f64_get(fit.gram, 0, 1), .5, 1e-14);
  CHECK_NEAR(datamunge_cmat_f64_get(fit.centered_gram, 0, 0), .25, 1e-14);
  CHECK_NEAR(fit.alpha.data[0], -1, 1e-14);
  CHECK_NEAR(fit.alpha.data[1], 1, 1e-14);
  CHECK_NEAR(fit.training.data[0], .5, 1e-14);
  CHECK_NEAR(fit.training.data[1], 1.5, 1e-14);
  CHECK_NEAR(fit.fitted.data[0], 2, 1e-14);
  CHECK_NEAR(fit.fitted.data[1], 0, 1e-14);
  CHECK_NEAR(fit.intercept, 1, 1e-14);
  CHECK_NEAR(fit.df, 1.5, 1e-14);
  const datamunge_stats_KernelRidgeDiagnostics metrics = datamunge_stats_KernelRidgeRegression_diagnostics(m);
  CHECK_NEAR(metrics.loo_rmse, 2, 1e-14);
  CHECK_NEAR(metrics.loo_r_squared, -3, 1e-14);
  CHECK_NEAR(metrics.rkhs_norm_squared, 1, 1e-14);
  CHECK_NEAR(metrics.objective, 1, 1e-14);
  CHECK(metrics.system_residual < 1e-13);
  const double raw_query[] = {1, NAN, 0};
  const datamunge_cmat_f64 query = {raw_query + 2, 3, 1, -1, 1};
  double predicted[3], weights[6], smoother[4];
  CHECK_OK(datamunge_stats_KernelRidgeRegression_predict(m, query, datamunge_vec_f64_of(predicted, 3),
      (datamunge_mat_f64){weights + 4, 3, 2, -2, 1}));
  CHECK_NEAR(predicted[0], .5, 1e-14);
  CHECK(isnan(predicted[1]) && !signbit(predicted[1]) && isnan(weights[2]));
  CHECK_NEAR(predicted[2], 1.5, 1e-14);
  CHECK_NEAR(weights[4], .75, 1e-14);
  CHECK_NEAR(weights[5], .25, 1e-14);
  CHECK_OK(datamunge_stats_KernelRidgeRegression_smoothing_matrix(m, datamunge_mat_f64_of(smoother, 2, 2)));
  CHECK_NEAR(smoother[0], .75, 1e-14);
  CHECK_NEAR(smoother[1], .25, 1e-14);
  const double actual[] = {0, 2};
  datamunge_stats_KernelRidgeScore score;
  CHECK_OK(datamunge_stats_KernelRidgeRegression_score(m, datamunge_cvec_f64_of(actual, 2),
      (datamunge_cvec_f64){predicted, 2, 2}, &score));
  CHECK_NEAR(score.rmse, .5, 1e-14);
  CHECK_NEAR(score.baseline_rmse, 1, 1e-14);
  double residual[2], loo[2], shrinkage[2], grid[3];
  CHECK_OK(datamunge_stats_KernelRidgeRegression_residuals(m, datamunge_vec_f64_of(residual, 2),
      datamunge_vec_f64_of(loo, 2)));
  CHECK_NEAR(loo[0], -2, 1e-14);
  CHECK_NEAR(residual[1], .5, 1e-14);
  CHECK_OK(datamunge_stats_KernelRidgeRegression_shrinkage(m, datamunge_vec_f64_of(shrinkage, 2)));
  CHECK((shrinkage[0] == 0 && fabs(shrinkage[1] - .5) < 1e-14) ||
      (shrinkage[1] == 0 && fabs(shrinkage[0] - .5) < 1e-14));
  CHECK_OK(datamunge_stats_KernelRidgeRegression_fit_grid(m, datamunge_vec_f64_of(grid, 3)));
  CHECK_NEAR(grid[0], -.05, 1e-14);
  CHECK_NEAR(grid[1], .5, 1e-14);
  CHECK_NEAR(grid[2], 1.05, 1e-14);
  datamunge_stats_KernelRidgeRegression_free(m);
}

/** @brief Verifies zero-penalty explicit deletions, tie order, and native plot layers. */
static void zero_and_plots(void) {
  const double x[] = {0, 0, 0}, y[] = {0, 1, 2}, penalties[] = {0, .1, 0};
  datamunge_stats_KernelRidgeRegressionOptions o = exact_options();
  o.lambda = -1;
  o.lambda_candidates = datamunge_cvec_f64_of(penalties, 3);
  datamunge_stats_KernelRidgeRegression* m = NULL;
  CHECK_OK(datamunge_stats_KernelRidgeRegression_create(datamunge_cmat_f64_of(x, 3, 1), datamunge_cvec_f64_of(y, 3),
      &o, &m));
  if (!m) return;
  const datamunge_stats_KernelRidgeRegressionView fit = datamunge_stats_KernelRidgeRegression_view(m);
  CHECK(fit.lambda == 0 && fit.lambda_selected && fit.best_candidate == 0 && fit.rank == 0);
  CHECK(fit.candidate_count == 3 && fit.lambda_grid.size == 3 && fit.cv_mse.data[0] == fit.cv_mse.data[2]);
  CHECK(fit.fitted.data[0] == 1.5 && fit.fitted.data[1] == 1 && fit.fitted.data[2] == .5);
  CHECK(fit.training.data[0] == 1 && fit.df == 1);
  datamunge_plot_RPlot* plot = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  if (plot) {
    datamunge_plot_PlotBuilder builder = datamunge_plot_RPlot_builder(plot);
    CHECK_OK(datamunge_stats_KernelRidgeRegression_plot_predicted_vs_actual(m, &builder));
    CHECK_OK(datamunge_stats_KernelRidgeRegression_plot_residuals_vs_fitted(m, &builder));
    CHECK_OK(datamunge_stats_KernelRidgeRegression_plot_cv_curve(m, &builder));
    CHECK_OK(datamunge_stats_KernelRidgeRegression_plot_fit(&builder, x, y, 3, x, fit.training.data, 3,
        datamunge_text_of("x"), datamunge_text_of("y")));
    datamunge_plot_PlotView scene;
    datamunge_plot_RPlot_view(plot, &scene);
    CHECK(scene.n_series == 8 && scene.n_ablines == 1);
    CHECK_STR(scene.title.data, "Kernel ridge fit");
    datamunge_plot_RPlot_free(plot);
  }
  datamunge_stats_KernelRidgeRegression_free(m);
}

/** @brief Checks the extended-precision polynomial kernel, including a negative base. */
static void polynomial_fit(void) {
  const double x[] = {-1, 2}, y[] = {-1, 2};
  datamunge_stats_KernelRidgeRegressionOptions o = exact_options();
  o.kernel = datamunge_text_of("polynomial");
  o.gamma = 1;
  o.coef0 = 0;
  o.degree = 3;
  datamunge_stats_KernelRidgeRegression* m = NULL;
  CHECK_OK(datamunge_stats_KernelRidgeRegression_create(datamunge_cmat_f64_of(x, 2, 1), datamunge_cvec_f64_of(y, 2),
      &o, &m));
  if (m) {
    const datamunge_stats_KernelRidgeRegressionView fit = datamunge_stats_KernelRidgeRegression_view(m);
    CHECK(datamunge_cmat_f64_get(fit.gram, 0, 1) == -8);
    CHECK(datamunge_cmat_f64_get(fit.gram, 1, 1) == 64);
  }
  datamunge_stats_KernelRidgeRegression_free(m);
}

/** @brief Supplies deterministic uniform and noise values in sequence. */
static datamunge_status draw(void* context, double* x, double* noise) {
  size_t* calls = context;
  *x = (*calls)++ * .25;
  *noise = .5;
  return DATAMUNGE_OK;
}

/** @brief Checks fold-local numeric refits, preserved labels, failures and wave generation. */
static void cross_validation(void) {
  const double x[] = {0, 1, 4, 5}, y[] = {0, 1, 4, 5};
  const size_t ids[] = {0, 0, 1, 1}, labels[] = {2, 3, 8, 9};
  datamunge_stats_KernelRidgeRegressionOptions opts[] = {exact_options(), exact_options()};
  opts[0].kernel = opts[1].kernel = datamunge_text_of("linear");
  opts[0].standardize = opts[1].standardize = true;
  datamunge_stats_KernelRidgeCVResult result = {0};
  const datamunge_cmat_f64 design = datamunge_cmat_f64_of(x, 4, 1);
  const datamunge_cvec_f64 response = datamunge_cvec_f64_of(y, 4);
  CHECK_OK(datamunge_stats_kernel_ridge_cross_validate(design, response, datamunge_cvec_sz_of(ids, 4),
      datamunge_cvec_sz_of(labels, 4), opts, 2, NULL, NULL, &result));
  CHECK(result.candidate_count == 2 && result.fold_count == 4 && result.prediction_count == 8);
  if (result.candidate_count == 2) CHECK(result.mse[0] == result.mse[1] && result.best_candidate == 0);
  if (result.fold_count == 4) {
    CHECK(result.feature_mean[0] == 4.5 && result.feature_mean[1] == .5);
    CHECK(result.feature_scale[0] == .5 && result.feature_scale[1] == .5);
    CHECK(result.folds[0].training == 2 && result.folds[0].validation == 2);
    CHECK(result.folds[1].fold == 1 && result.folds[2].candidate == 1);
    CHECK(result.predictions[0].row == 2 && result.predictions[2].row == 8);
    CHECK_NEAR(result.predictions[0].prediction, .9, 1e-13);
  }
  datamunge_stats_KernelRidgeCVResult_clear(&result);
  datamunge_stats_KernelRidgeCVResult_clear(&result);
  CHECK(result.predictions == NULL && result.fold_count == 0);
  const size_t noncontiguous[] = {0, 0, 2, 2};
  CHECK_STATUS(datamunge_stats_kernel_ridge_cross_validate(design, response,
      datamunge_cvec_sz_of(noncontiguous, 4), (datamunge_cvec_sz){0}, opts, 2, NULL, NULL, &result),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "KRR CV: contiguous retained fold IDs required");

  double wave_x[3], wave_y[3], truth[3];
  size_t calls = 0;
  CHECK_OK(datamunge_stats_kernel_ridge_wave(NULL, .5, datamunge_vec_f64_of(wave_x, 3),
      datamunge_vec_f64_of(wave_y, 3), datamunge_vec_f64_of(truth, 3), draw, &calls));
  CHECK(calls == 3 && wave_x[1] == .25);
  CHECK(truth[0] == 0 && truth[1] == 1 && wave_y[0] == .5 && wave_y[1] == 1.5);
  datamunge_random_SplitMix64 random;
  datamunge_random_SplitMix64_seed(&random, 42);
  datamunge_random_Source source = datamunge_random_SplitMix64_source(&random);
  CHECK_OK(datamunge_stats_kernel_ridge_wave(&source, .5, datamunge_vec_f64_of(wave_x, 3),
      datamunge_vec_f64_of(wave_y, 3), datamunge_vec_f64_of(truth, 3), NULL, NULL));
  CHECK(wave_x[0] >= 0 && wave_x[0] < 1 && isfinite(wave_y[0]));
  CHECK_NEAR(truth[0], sin(2 * acos(-1.) * wave_x[0]), 1e-15);
}

int main(void) {
  exact_fit();
  zero_and_plots();
  polynomial_fit();
  cross_validation();
  return check_finish();
}
