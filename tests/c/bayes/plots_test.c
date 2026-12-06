/** @file plots_test.c
 *  @brief Checks the Bayesian posterior plot builders and strided draw inputs.
 */
#include <datamunge/bayes/plots.h>

#include "../check.h"

#include <math.h>

/** @brief Creates a fresh destination with no existing layers. */
static datamunge_plot_PlotBuilder fresh(datamunge_plot_RPlot** plot) {
  datamunge_plot_RPlot_free(*plot);
  *plot = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(plot));
  return datamunge_plot_RPlot_builder(*plot);
}

/** @brief Exercises the remaining native diagnostic panels and chain adapters. */
static void check_diagnostics(datamunge_plot_RPlot** owned, datamunge_plot_PlotBuilder* panels) {
  const double a[] = {2, 0, 1, 4, -1, 2, 3, 2, 1, 4};
  const double b[] = {3, 1, 2, 3, 1, 0, 2, 4, 1, 0};
  const datamunge_cvec_f64 rows[] = {{a, 10, 1}, {b + 9, 10, -1}};
  const datamunge_bayes_PlotChains chains = {rows, 2};
  const datamunge_text name = datamunge_text_of("theta");
  datamunge_plot_PlotView view;

  double flattened[20], extracted[3];
  CHECK_OK(datamunge_bayes_pool_plot_chains(chains, flattened, 20));
  CHECK(flattened[9] == 4 && flattened[10] == 0 && flattened[19] == 3);
  CHECK_STATUS(datamunge_bayes_pool_plot_chains(chains, flattened, 19), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_OK(datamunge_bayes_extract_trace(rows, 2, rows + 1, 1, 2, extracted, 3));
  CHECK(extracted[0] == 1 && extracted[1] == 4 && extracted[2] == 4);
  CHECK_STATUS(datamunge_bayes_extract_trace(rows, 2, rows + 1, 1, 10, extracted, 3), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_trace: parameter index out of range");
  const int flags[] = {0, -1}, extra[] = {2, 0};
  const datamunge_bayes_PlotIntRow flag_rows[] = {{flags, 2}, {NULL, 0}, {extra, 2}};
  int joined[4];
  CHECK_OK(datamunge_bayes_pool_divergent(flag_rows, 3, joined, 4));
  CHECK(joined[1] == -1 && joined[2] == 2);

  panels[0] = fresh(owned);
  CHECK_OK(datamunge_bayes_plot_trace(panels, &chains, 1, &name, 1, 2));
  datamunge_plot_RPlot_view(owned[0], &view);
  CHECK_STR(view.title.data, "Trace of theta");
  CHECK_CONTAINS(view.subtitle.data, "shaded: 2 warmup iterations");
  CHECK(view.n_series == 3);
  if (view.n_series == 3) CHECK(view.series[0].x[1] == 2.5 && view.series[2].y[9] == 3);
  CHECK_STATUS(datamunge_bayes_plot_trace(panels, &chains, 1, &name, 1, 7), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_trace: warmup must leave at least 4 kept draws");

  panels[0] = fresh(owned);
  CHECK_OK(datamunge_bayes_plot_rank(panels, &chains, 1, &name, 1, 4));
  datamunge_plot_RPlot_view(owned[0], &view);
  CHECK_STR(view.x_label.data, "Rank bin (5 draws each)");
  CHECK(view.n_series == 3);
  if (view.n_series == 3) {
    double total = 0;
    for (size_t i = 0; i < view.series[2].ny; i += 2) total += view.series[2].y[i];
    CHECK(total == 10);
  }

  panels[0] = fresh(owned);
  CHECK_OK(datamunge_bayes_plot_chain_autocorrelation(panels, &chains, 1, &name, 1, 9));
  datamunge_plot_RPlot_view(owned[0], &view);
  CHECK_CONTAINS(view.subtitle.data, "of 20 draws");
  CHECK(view.n_series == 2);
  if (view.n_series == 2) CHECK(view.series[0].y[0] == 1 && view.series[1].nx == 10);
  CHECK_STATUS(datamunge_bayes_plot_chain_autocorrelation(panels, &chains, 1, &name, 1, 10), DATAMUNGE_INVALID_ARGUMENT);

  for (size_t i = 0; i < 3; ++i) panels[i] = fresh(owned + i);
  CHECK_OK(datamunge_bayes_plot_ess(panels, chains, name, 4));
  datamunge_plot_RPlot_view(owned[0], &view);
  CHECK_STR(view.subtitle.data, "4 quantile intervals; red: 400");
  datamunge_plot_RPlot_view(owned[2], &view);
  CHECK(view.n_series == 4);
  if (view.n_series == 4) CHECK(view.series[0].x[0] == 16 && view.series[2].x[2] == 20);

  for (size_t i = 0; i < 2; ++i) panels[i] = fresh(owned + i);
  CHECK_OK(datamunge_bayes_plot_convergence(panels, &chains, 1, &name, 1));
  datamunge_plot_RPlot_view(owned[0], &view);
  CHECK_STR(view.title.data, "Rank-normalized R-hat");
  CHECK(view.n_series == 1 && view.n_y_tick_labels == 1);
  datamunge_plot_RPlot_view(owned[1], &view);
  CHECK(view.n_series == 2 && view.n_ablines == 1);

  for (size_t i = 0; i < 3; ++i) panels[i] = fresh(owned + i);
  const int depth[] = {2, 4}, warm_depth[] = {3};
  const double warm[] = {.5, .2}, accept[] = {.8, .9};
  datamunge_bayes_SamplerPlotChain run = {.warmup_step_size = {warm, 2, 1}, .warmup_depth = {warm_depth, 1},
      .depth = {depth, 2}, .accept = {accept, 2, 1}, .divergent = {flags, 2}, .draws = 2, .final_step_size = .1};
  CHECK_OK(datamunge_bayes_plot_sampler_parameters(panels, &run, 1, .8));
  datamunge_plot_RPlot_view(owned[0], &view);
  CHECK_STR(view.subtitle.data, "log10 scale; final 0.1");
  datamunge_plot_RPlot_view(owned[1], &view);
  CHECK_STR(view.subtitle.data, "red: 1 divergent iterations; shaded: warmup");
  CHECK(view.n_series == 3);
  if (view.n_series == 3) CHECK(isnan(view.series[0].y[1]) && view.series[1].x[0] == 4 && view.series[1].y[0] == 4);
  datamunge_plot_RPlot_view(owned[2], &view);
  CHECK(view.n_ablines == 1);
  run.accept.size = 1;
  CHECK_STATUS(datamunge_bayes_plot_sampler_parameters(panels, &run, 1, .8), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_sampler_parameters: chains lack per-draw diagnostics");
}

int main(void) {
  datamunge_plot_RPlot* owned[4] = {0};
  datamunge_plot_PlotBuilder panels[4];
  for (size_t i = 0; i < 4; ++i) panels[i] = fresh(owned + i);
  const double values[] = {0, 14, 1, 13, 2, 12, 3, 11, 4, 10};
  const datamunge_cvec_f64 draws[] = {{values, 5, 2}, {values + 9, 5, -2}};
  const datamunge_text names[] = {{ "theta", 5 }, { "beta", 4 }};
  const int divergent[] = {0, -1, 0, 0, 1};
  datamunge_plot_PlotView view;
  datamunge_bayes_PosteriorPlotOptions options = {
      .mass = 0.8, .hdi = true, .median = true, .has_rope = true, .rope_lower = 1, .rope_upper = 3,
      .reference = 2, .bins = 6
  };
  CHECK_OK(datamunge_bayes_plot_posterior(panels, draws[0], names[0], options));
  datamunge_plot_RPlot_view(owned[0], &view);
  CHECK_STR(view.title.data, "Posterior of theta");
  CHECK_STR(view.subtitle.data, "median 2; 80% HDI [0, 3]; P(in ROPE [1, 3]) = 0.600; red: 2");
  CHECK(view.n_series == 11);
  if (view.n_series == 11) CHECK(view.series[8].x[0] == 0 && view.series[8].x[1] == 3);
  CHECK(view.n_ablines == 1);
  options.has_rope = false;
  options.hdi = false;
  options.median = false;
  options.reference = NAN;
  panels[0] = fresh(owned);
  CHECK_OK(datamunge_bayes_plot_posterior(panels, draws[1], names[1], options));
  datamunge_plot_RPlot_view(owned[0], &view);
  CHECK_STR(view.subtitle.data, "mean 12; 80% interval [10.4, 13.6]");
  options.mass = 0;
  CHECK_STATUS(datamunge_bayes_plot_posterior(panels, draws[1], names[1], options), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_posterior: mass must be in (0, 1)");

  panels[0] = fresh(owned);
  CHECK_OK(datamunge_bayes_plot_posterior_intervals(panels, draws, 2, names, 2, false, NAN));
  datamunge_plot_RPlot_view(owned[0], &view);
  CHECK_STR(view.title.data, "Posterior intervals");
  CHECK(view.n_y_tick_labels == 2);
  if (view.n_y_tick_labels == 2) CHECK_STR(view.y_tick_labels[0].data, "beta");
  panels[0] = fresh(owned);
  CHECK_OK(datamunge_bayes_plot_posterior_intervals(panels, draws, 2, names, 2, true, 1));
  datamunge_plot_RPlot_view(owned[0], &view);
  CHECK_STR(view.title.data, "Posterior densities");
  CHECK_STR(view.subtitle.data, "2 parameters");
  CHECK(view.n_ablines == 1);
  CHECK_STATUS(datamunge_bayes_plot_posterior_intervals(panels, draws, 2, names, 1, false, NAN), DATAMUNGE_INVALID_ARGUMENT);

  panels[0] = fresh(owned);
  CHECK_OK(datamunge_bayes_plot_pairs(panels, 4, draws, 2, names, 2, divergent, 5));
  datamunge_plot_RPlot_view(owned[1], &view);
  CHECK(view.n_series == 2);
  if (view.n_series == 2) {
    CHECK(view.series[0].nx == 3);
    CHECK(view.series[1].nx == 2);
    CHECK(view.series[1].x[0] == 11 && view.series[1].x[1] == 14);
    CHECK(view.series[1].y[0] == 1 && view.series[1].y[1] == 4);
  }
  CHECK_STATUS(datamunge_bayes_plot_pairs(panels, 2, draws, 2, names, 2, divergent, 5), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_bayes_plot_pairs(panels, 4, draws, 2, names, 2, divergent, 2), DATAMUNGE_INVALID_ARGUMENT);

  panels[0] = fresh(owned);
  CHECK_OK(datamunge_bayes_plot_parallel(panels, draws, 2, names, 2, divergent, 5, false, 2));
  datamunge_plot_RPlot_view(owned[0], &view);
  CHECK_STR(view.subtitle.data, "2 of 5 draws divergent (red)");
  CHECK(view.n_series == 4);
  if (view.n_series == 4) {
    CHECK(view.series[0].y[0] == 0 && view.series[1].y[0] == 2);
    CHECK(view.series[2].y[0] == 1 && view.series[3].y[0] == 4);
  }

  panels[0] = fresh(owned);
  CHECK_OK(datamunge_bayes_plot_prior_posterior_panel(panels, draws[0], draws[1], names[0], true));
  datamunge_plot_RPlot_view(owned[0], &view);
  CHECK_STR(view.subtitle.data, "posterior IQR / prior IQR = 1.00");
  CHECK(view.n_series == 4);
  if (view.n_series == 4) {
    CHECK_STR(view.series[1].label.data, "prior");
    CHECK_STR(view.series[3].label.data, "posterior");
  }
  CHECK_STATUS(datamunge_bayes_plot_prior_posterior_panel(panels, datamunge_cvec_f64_of(values, 1), draws[1],
      names[0], true), DATAMUNGE_INVALID_ARGUMENT);

  panels[0] = fresh(owned);
  CHECK_OK(datamunge_bayes_plot_energy(panels, draws, 2));
  datamunge_plot_RPlot_view(owned[0], &view);
  CHECK_STR(view.title.data, "Energy");
  CHECK_STR(view.subtitle.data, "E-BFMI by chain: 0.40, 0.40 (below 0.3 is a warning)");
  CHECK(view.n_series == 4);
  if (view.n_series == 4) CHECK_STR(view.series[3].label.data, "energy transition ΔE");
  CHECK_STATUS(datamunge_bayes_plot_energy(panels, NULL, 0), DATAMUNGE_INVALID_ARGUMENT);
  const double constant[] = {2, 2, 2, 2};
  const datamunge_cvec_f64 flat = datamunge_cvec_f64_of(constant, 4);
  CHECK_STATUS(datamunge_bayes_plot_energy(panels, &flat, 1), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "energy_bfmi: energy is constant");
  check_diagnostics(owned, panels);
  for (size_t i = 0; i < 4; ++i) datamunge_plot_RPlot_free(owned[i]);
  return check_finish();
}
