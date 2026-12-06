/** @file inference_plots_test.c
 *  @brief Exercises all native Bayesian inference figure builders. */
#include <datamunge/bayes/inference_plots.h>

#include "../check.h"

int main(void) {
  datamunge_plot_RPlot* owned[4] = {0};
  datamunge_plot_PlotBuilder panels[4];
  for (size_t i = 0; i < 4; ++i) {
    CHECK_OK(datamunge_plot_RPlot_create(&owned[i]));
    if (!owned[i]) goto done;
    panels[i] = datamunge_plot_RPlot_builder(owned[i]);
  }
  datamunge_plot_PlotView view;
  const double history[] = {-4, -3};
  CHECK_OK(datamunge_bayes_plot_variational_elbo(panels, datamunge_cvec_f64_of(history, 2), 20, true, -3, 10));
  datamunge_plot_RPlot_view(owned[0], &view);
  CHECK_STR(view.subtitle.data, "20 iterations; converged; final ELBO -3");
  CHECK(view.n_series == 2);
  if (view.n_series == 2) CHECK(view.series[0].x[0] == 10 && view.series[0].x[1] == 20);

  const double draws[] = {-1, 0, 1}, reference[] = {-2, 0, 2};
  const datamunge_cvec_f64 v[] = {{draws, 1, 1}, {draws + 1, 1, 1}, {draws + 2, 1, 1}};
  const datamunge_cvec_f64 r[] = {{reference, 1, 1}, {reference + 1, 1, 1}, {reference + 2, 1, 1}};
  const datamunge_text theta = datamunge_text_of("theta");
  CHECK_OK(datamunge_bayes_plot_variational_marginal(panels, v, 3, r, 3, 0, theta));
  datamunge_plot_RPlot_view(owned[0], &view);
  CHECK_STR(view.subtitle.data, "SD ratio (variational / reference) 0.50");
  CHECK_STATUS(datamunge_bayes_plot_variational_marginal(panels, v, 3, r, 3, 1, theta), DATAMUNGE_INVALID_ARGUMENT);

  const size_t ancestors[] = {1, 1, 2, 2};
  datamunge_bayes_SmcPlotStage stage[] = {{.5, 3, .3, .8, true, {ancestors, 4, 1}}, {1, 4, .5, 1.2, false, {0}}};
  CHECK_OK(datamunge_bayes_plot_smc(panels, stage, 2, 4, -4, .5));
  datamunge_plot_RPlot_view(owned[3], &view);
  CHECK_STR(view.subtitle.data, "final particles descend from 2 of 4 initial particles");
  CHECK(view.n_series == 1);
  if (view.n_series == 1) CHECK(view.series[0].nx == 16);
  const size_t malformed[] = {0, 1, 2, 4};
  stage[0].ancestors.data = malformed;
  CHECK_STATUS(datamunge_bayes_plot_smc(panels, stage, 2, 4, -4, .5), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_smc: ancestor index out of range");

  double ratios[40];
  for (size_t j = 0; j < 40; ++j) ratios[j] = (double)j / 11;
  CHECK_OK(datamunge_bayes_plot_importance_weights(panels, panels + 1, datamunge_cvec_f64_of(ratios, 40), 1));
  datamunge_plot_RPlot_view(owned[0], &view);
  CHECK_STR(view.title.data, "Normalised importance weights");
  CHECK_CONTAINS(view.subtitle.data, "of 40 draws");
  datamunge_plot_RPlot_view(owned[1], &view);
  CHECK_STR(view.title.data, "Pareto tail fit");
  CHECK_STATUS(datamunge_bayes_plot_importance_weights(panels, panels + 1, datamunge_cvec_f64_of(ratios, 24), 1),
               DATAMUNGE_INVALID_ARGUMENT);

  const double density[] = {.1, .8, .1}, edge[] = {.1, .2, .1}, middle[] = {.2, .8, .2};
  const datamunge_cvec_f64 grids[] = {{draws, 3, 1}, {draws, 3, 1}};
  const datamunge_cvec_f64 marginals[] = {{density, 3, 1}, {density, 3, 1}};
  const datamunge_cvec_f64 joint[] = {{edge, 3, 1}, {middle, 3, 1}, {edge, 3, 1}};
  const datamunge_text names[] = {{"x", 1}, {"y", 1}};
  CHECK_OK(datamunge_bayes_plot_grid_marginal(panels, grids[0], marginals[0], names[0], 0, 1, .5));
  datamunge_plot_RPlot_view(owned[0], &view);
  CHECK_STR(view.subtitle.data, "mean 0, SD 1; 50% HDR (shaded) in 1 piece");
  CHECK_OK(datamunge_bayes_plot_grid_joint(panels, grids, marginals, joint, 3, names, datamunge_cvec_f64_of(NULL, 0), .2));
  datamunge_plot_RPlot_view(owned[0], &view);
  CHECK_STR(view.title.data, "x and y");
  CHECK_STATUS(datamunge_bayes_plot_grid_joint(panels, grids, marginals, joint, 2, names,
      datamunge_cvec_f64_of(NULL, 0), .2), DATAMUNGE_INVALID_ARGUMENT);

  const double hyper[] = {2, 1}, weights[] = {.75, .25}, volumes[] = {3, 1};
  const double log_posterior[] = {-2, -4}, covariance[] = {1};
  const datamunge_cvec_f64 means[] = {{draws + 1, 1, 1}, {draws + 1, 1, 1}};
  const datamunge_cmat_f64 covariances[] = {{covariance, 1, 1, 1, 1}, {covariance, 1, 1, 1, 1}};
  const datamunge_bayes_INLAResultView fit = {
    .theta_dim = 1, .theta_grid = {hyper, 2, 1}, .theta_grid_weights = {weights, 2, 1},
    .theta_grid_cell_volumes = {volumes, 2, 1}, .theta_log_posterior = {log_posterior, 2, 1},
    .conditional_means = means, .conditional_means_size = 2,
    .conditional_covariances = covariances, .conditional_covariances_size = 2
  };
  CHECK_OK(datamunge_bayes_plot_inla_marginal(panels, &fit, 0, theta, 1, 1.5, .5));
  datamunge_plot_RPlot_view(owned[0], &view);
  CHECK_STR(view.subtitle.data, "mean 1.5, SD 0.5; 2 integration points");
  CHECK_OK(datamunge_bayes_plot_inla_points(panels + 1, &fit, &theta, 2, .05));
  datamunge_plot_RPlot_view(owned[1], &view);
  CHECK_STR(view.subtitle.data, "2 retained, 2 skipped; largest weight 0.750; edge mass 0.05");
  datamunge_plot_RPlot_view(owned[2], &view);
  const size_t preceding_layers = view.n_series;
  CHECK_OK(datamunge_bayes_plot_inla_latent(panels + 2, &fit, datamunge_cvec_sz_of(NULL, 0), NULL, .95));
  datamunge_plot_RPlot_view(owned[2], &view);
  CHECK_STR(view.subtitle.data, "mixture mean and 95% interval");
  CHECK(view.n_series == preceding_layers + 2);
  if (view.n_series == preceding_layers + 2) {
    CHECK_NEAR(view.series[view.n_series - 2].x[0], -1.959963984540054, 1e-12);
    CHECK_NEAR(view.series[view.n_series - 2].x[1], 1.959963984540054, 1e-12);
  }
  CHECK(view.n_y_tick_labels == 1);
  if (view.n_y_tick_labels == 1) CHECK_STR(view.y_tick_labels[0].data, "x[0]");
done:
  for (size_t i = 0; i < 4; ++i) datamunge_plot_RPlot_free(owned[i]);
  return check_finish();
}
