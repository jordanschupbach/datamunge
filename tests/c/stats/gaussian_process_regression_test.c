/** @file gaussian_process_regression_test.c
 *  @brief Exact GP fit and prediction checks from a C caller.
 */
#include "../check.h"

#include <datamunge/stats/gaussian_process_regression.h>

/** @brief Writable array columns for four pointwise prediction results. */
static datamunge_stats_GaussianProcessRegressionPrediction prediction(double output[8]) {
  return (datamunge_stats_GaussianProcessRegressionPrediction){
      {output, 2, 4}, {output + 1, 2, 4}, {output + 2, 2, 4}, {output + 3, 2, 4}};
}

/** @brief Checks the profiled two-row oracle, independent of input storage and layout. */
static void exact_fit(void) {
  double coordinates[] = {1, NAN, 0, NAN}, response[] = {1, NAN, -1, NAN};
  const datamunge_cmat_f64 design = {coordinates + 2, 2, 1, -2, 1};
  const datamunge_cvec_f64 y = {response + 2, 2, -2};
  datamunge_stats_GaussianProcessRegressionOptions options = datamunge_stats_GaussianProcessRegressionOptions_default();
  options.length_scale = 1 / sqrt(2 * log(2.0));
  options.noise_ratio = .5;
  options.jitter_ratio = 0;
  options.standardize = false;
  CHECK_OK(datamunge_stats_GaussianProcessRegressionOptions_check(&options));
  datamunge_stats_GaussianProcessRegression* gp = NULL;
  CHECK_OK(datamunge_stats_GaussianProcessRegression_create(design, y, &options, &gp));
  if (!gp) return;
  coordinates[2] = response[2] = INFINITY;
  const datamunge_stats_GaussianProcessRegressionView fit = datamunge_stats_GaussianProcessRegression_view(gp);
  CHECK(fit.observations == 2 && fit.predictors == 1);
  CHECK_NEAR(fit.signal_variance, 1, 2e-15);
  CHECK(fit.response_mean == 0 && fit.response_scale == 1 && fit.feature_scale.data[0] == 1);
  CHECK(fit.observed.data[0] == -1 && fit.observed.data[1] == 1);
  CHECK_NEAR(fit.fitted.data[0], 1.0 / 3, 2e-15);
  CHECK_NEAR(fit.fitted.data[1], -1.0 / 3, 2e-15);
  CHECK_NEAR(fit.posterior.data[0], -.5, 2e-15);
  CHECK_NEAR(fit.loo_sd.data[0], sqrt(4.0 / 3), 2e-15);
  CHECK(fit.search_count == 1 && fit.search[0].selected);
  CHECK(fit.search[0].log_likelihood == fit.log_likelihood && fit.length_profile.data[0] == fit.log_likelihood);
  const datamunge_stats_GaussianProcessFitSummary summary = datamunge_stats_GaussianProcessRegression_summary(gp);
  CHECK_NEAR(summary.rmse, 4.0 / 3, 2e-15);
  CHECK_NEAR(summary.posterior_rmse, .5, 2e-15);
  CHECK_NEAR(summary.noise_variance_y, .5, 2e-15);
  CHECK(summary.log_likelihood_original == datamunge_stats_GaussianProcessRegression_log_marginal_likelihood_original(gp));

  const double raw_query[] = {0, 1};
  const datamunge_cmat_f64 query = datamunge_cmat_f64_of(raw_query, 2, 1);
  double latent[8], noisy[8];
  CHECK_OK(datamunge_stats_GaussianProcessRegression_predict(gp, query, .95, false, prediction(latent)));
  CHECK_OK(datamunge_stats_GaussianProcessRegression_predict(gp, query, .95, true, prediction(noisy)));
  CHECK_NEAR(latent[0], -.5, 2e-15);
  CHECK_NEAR(latent[4], .5, 2e-15);
  CHECK_NEAR(noisy[1] * noisy[1] - latent[1] * latent[1], .5, 2e-15);
  CHECK_NEAR(latent[3] - latent[0], 1.959963984540054 * latent[1], 2e-15);
  double prior[4], posterior[4], observed[4];
  CHECK_OK(datamunge_stats_GaussianProcessRegression_covariance(gp, query, true, true,
      datamunge_mat_f64_of(prior, 2, 2)));
  CHECK_OK(datamunge_stats_GaussianProcessRegression_covariance(gp, query, false, false,
      datamunge_mat_f64_of(posterior, 2, 2)));
  CHECK_OK(datamunge_stats_GaussianProcessRegression_covariance(gp, query, false, true,
      datamunge_mat_f64_of(observed, 2, 2)));
  CHECK_NEAR(prior[0], 1, 2e-15);
  CHECK_NEAR(prior[1], .5, 2e-15);
  CHECK_NEAR(posterior[0], latent[1] * latent[1], 2e-15);
  CHECK_NEAR(observed[3], noisy[5] * noisy[5], 2e-15);
  CHECK(observed[1] == posterior[1] && posterior[1] == posterior[2]);

  const datamunge_cvec_f64 mean = {latent, 2, 4}, latent_sd = {latent + 1, 2, 4};
  double sd[2], lo[2], hi[2];
  CHECK_OK(datamunge_stats_GaussianProcessRegression_observation_intervals(gp, .95, mean, latent_sd,
      datamunge_vec_f64_of(sd, 2), datamunge_vec_f64_of(lo, 2), datamunge_vec_f64_of(hi, 2)));
  CHECK_NEAR(sd[0], noisy[1], 2e-15);
  CHECK_NEAR(hi[1], noisy[7], 2e-15);
  const double targets[] = {NAN, 1};
  const uint8_t present[] = {0, 1};
  datamunge_stats_GaussianProcessScore score;
  CHECK_OK(datamunge_stats_GaussianProcessRegression_score(datamunge_cvec_f64_of(targets, 2),
      datamunge_cvec_u8_of(present, 2), mean, datamunge_cvec_f64_of(sd, 2),
      (datamunge_cvec_f64){latent + 2, 2, 4}, (datamunge_cvec_f64){latent + 3, 2, 4},
      datamunge_cvec_f64_of(lo, 2), datamunge_cvec_f64_of(hi, 2), &score));
  CHECK(score.n == 1 && score.r_squared == 0 && score.observation_coverage == 1);
  CHECK_NEAR(score.mae, .5, 2e-15);
  CHECK_NEAR(score.mean_observation_width, hi[1] - lo[1], 2e-15);
  CHECK(isfinite(score.mean_nlpd));
  double residual[2], z[2];
  CHECK_OK(datamunge_stats_GaussianProcessRegression_residuals(gp, datamunge_vec_f64_of(residual, 2),
      datamunge_vec_f64_of(z, 2)));
  CHECK_NEAR(residual[0], -4.0 / 3, 2e-15);
  CHECK_NEAR(z[0], -sqrt(4.0 / 3), 2e-15);
  double grid[3];
  CHECK_OK(datamunge_stats_GaussianProcessRegression_fit_grid(gp, datamunge_vec_f64_of(grid, 3)));
  CHECK_NEAR(grid[0], -.05, 1e-15);
  CHECK_NEAR(grid[1], .5, 1e-15);
  CHECK_NEAR(grid[2], 1.05, 1e-15);
  CHECK_STATUS(datamunge_stats_GaussianProcessRegression_predict(gp, query, 1, false, prediction(latent)),
      DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "GaussianProcessRegression: level must be finite and in (0,1)");
  datamunge_stats_GaussianProcessRegression_free(gp);
}

/** @brief Checks grid order, failed candidates and native diagnostic builders. */
static void profiles_and_plots(void) {
  const double data[] = {0, 1, 2}, y[] = {3, 3, 3};
  datamunge_stats_GaussianProcessRegressionOptions options = datamunge_stats_GaussianProcessRegressionOptions_default();
  options.n_length_scale_grid = 3;
  options.n_noise_grid = 2;
  datamunge_stats_GaussianProcessRegression* gp = NULL;
  CHECK_OK(datamunge_stats_GaussianProcessRegression_create(datamunge_cmat_f64_of(data, 3, 1),
      datamunge_cvec_f64_of(y, 3), &options, &gp));
  if (!gp) return;
  const datamunge_stats_GaussianProcessRegressionView result = datamunge_stats_GaussianProcessRegression_view(gp);
  CHECK(result.search_count == 6 && result.length_grid.size == 3);
  CHECK(result.search[0].length_scale == result.search[1].length_scale);
  CHECK(result.search[0].noise_ratio < result.search[1].noise_ratio);
  CHECK(result.signal_variance == 1e-12 && result.response_scale == 1 && result.response_mean == 3);
  CHECK(datamunge_stats_GaussianProcessRegression_summary(gp).r_squared == 1);
  datamunge_plot_RPlot* plot = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  if (plot) {
    datamunge_plot_PlotBuilder builder = datamunge_plot_RPlot_builder(plot);
    CHECK_OK(datamunge_stats_GaussianProcessRegression_plot_length_scale_profile(gp, &builder));
    CHECK_OK(datamunge_stats_GaussianProcessRegression_plot_residuals_vs_fitted(gp, &builder));
    CHECK_OK(datamunge_stats_GaussianProcessRegression_plot_predicted_vs_actual(gp, &builder));
    CHECK_OK(datamunge_stats_GaussianProcessRegression_plot_fit(&builder, data, y, 3, data, y, y, y, 3,
        datamunge_text_of("feature"), datamunge_text_of("response")));
    datamunge_plot_PlotView scene;
    datamunge_plot_RPlot_view(plot, &scene);
    CHECK_STR(scene.title.data, "GP mean and pointwise latent interval");
    CHECK_STR(scene.x_label.data, "feature");
    CHECK(scene.n_series == 9 && scene.n_ablines == 1);
    datamunge_plot_RPlot_free(plot);
  }
  datamunge_stats_GaussianProcessRegression_free(gp);

  const double duplicate[] = {0, 0};
  options.length_scale = 1;
  options.noise_ratio = options.jitter_ratio = 0;
  gp = NULL;
  CHECK_STATUS(datamunge_stats_GaussianProcessRegression_create(datamunge_cmat_f64_of(duplicate, 2, 1),
      datamunge_cvec_f64_of(y, 2), &options, &gp), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "GaussianProcessRegression: no finite positive-definite candidate");
  CHECK(gp == NULL);
  datamunge_stats_GaussianProcessRegression_free(gp);
}

int main(void) {
  exact_fit();
  profiles_and_plots();
  return check_finish();
}
