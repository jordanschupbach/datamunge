/* Tests for extreme_plots.h: GEV and GPD diagnostic panels and threshold-choice panels. */
#include <datamunge/stats/extreme_plots.h>

#include <datamunge/plot/plot.h>
#include <datamunge/stats/gev.h>
#include <datamunge/stats/gpd.h>

#include "../check.h"

#include <math.h>
#include <string.h>

static int text_is(datamunge_text t, const char* s) { return t.size == strlen(s) && memcmp(t.data, s, t.size) == 0; }
static int text_starts(datamunge_text t, const char* s) { return t.size >= strlen(s) && memcmp(t.data, s, strlen(s)) == 0; }

static datamunge_plot_RPlot* plots[4];
static datamunge_plot_PlotBuilder b[4];
static datamunge_plot_PlotBuilder* ptrs[4];

static void fresh(void) {
  int i;
  for (i = 0; i < 4; ++i) {
    if (plots[i]) datamunge_plot_RPlot_free(plots[i]);
    CHECK_OK(datamunge_plot_RPlot_create(&plots[i]));
    b[i] = datamunge_plot_RPlot_builder(plots[i]);
    ptrs[i] = &b[i];
  }
}

int main(void) {
  const double maxima[12] = {3.1, 2.4, 5.0, 2.9, 3.6, 4.2, 2.2, 3.3, 6.1, 2.7, 3.9, 3.0};
  const double periods[3] = {50, 2, 10};
  datamunge_stats_GevFit gev;
  datamunge_stats_GpdFit gpd;
  datamunge_stats_ThresholdDiagnostic td[3];
  datamunge_plot_PlotView v;
  double data[60];
  int i;
  fresh();
  CHECK_OK(datamunge_stats_fit_gev(maxima, 12, NULL, &gev));
  {
    const datamunge_cmat_f64 cov = datamunge_cmat_f64_of(gev.covariance, gev.covariance_size, gev.covariance_size);
    CHECK_OK(datamunge_stats_plot_gev_diagnostics(ptrs, gev.location, gev.scale, gev.shape, gev.log_likelihood, cov,
                                                  maxima, 12, periods, 3, 0.95));
    datamunge_plot_RPlot_view(plots[0], &v);
    CHECK(text_is(v.title, "Probability plot") && text_is(v.x_label, "Empirical"));
    /* Empirical probabilities i / (n + 1) against the model CDF. */
    CHECK(v.series[1].nx == 12 && v.series[1].x[0] == 1.0 / 13);
    datamunge_plot_RPlot_view(plots[1], &v);
    CHECK(text_is(v.subtitle, "sorted maxima against model quantiles") && v.series[1].y[0] == 2.2);
    datamunge_plot_RPlot_view(plots[2], &v);
    CHECK(text_is(v.title, "Return levels") && text_is(v.x_label, "log10 return period (blocks)"));
    CHECK(text_starts(v.subtitle, "ξ = ") && strstr(v.subtitle.data, "% profile intervals") != NULL);
    /* Periods sorted: the fitted-level line starts at log10 2. */
    CHECK(text_is(v.series[1].label, "fitted level") && v.series[1].nx == 3);
    CHECK_NEAR(v.series[1].x[0], log10(2.0), 1e-15);
    datamunge_plot_RPlot_view(plots[3], &v);
    CHECK(text_is(v.subtitle, "fitted density over a histogram of 12 maxima") && text_is(v.x_label, "maxima"));
    CHECK(v.settings->y_min == 0);
    fresh();
    CHECK_STATUS(datamunge_stats_plot_gev_diagnostics(ptrs, gev.location, gev.scale, gev.shape, gev.log_likelihood,
                                                      cov, maxima, 4, periods, 3, 0.95),
                 DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "plot_gev_diagnostics: need at least 5 maxima");
    CHECK_STATUS(datamunge_stats_plot_gev_diagnostics(ptrs, gev.location, gev.scale, gev.shape, gev.log_likelihood,
                                                      cov, maxima, 12, periods, 0, 0.95),
                 DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "plot_gev_diagnostics: need return periods");
    CHECK_STATUS(datamunge_stats_plot_gev_diagnostics(ptrs, gev.location, gev.scale, gev.shape, gev.log_likelihood,
                                                      cov, maxima, 12, maxima, 12, 1.0),
                 DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "plot_gev_diagnostics: confidence must lie in (0, 1)");
  }
  /* GPD: a deterministic sample with 34 values above the threshold 1. */
  for (i = 0; i < 60; ++i) data[i] = i % 2 ? 0.02 * i : 1 + 0.05 * i + 0.001 * i * i;
  fresh();
  CHECK_OK(datamunge_stats_fit_gpd(data, 60, 1.0, NULL, &gpd));
  CHECK_OK(datamunge_stats_plot_gpd_diagnostics(ptrs, &gpd, data, 60, 10, periods, 3, 0.9, 1.0));
  datamunge_plot_RPlot_view(plots[2], &v);
  CHECK(text_starts(v.subtitle, "u = 1, ξ = ") && text_is(v.x_label, "log10 return period (periods)"));
  datamunge_plot_RPlot_view(plots[3], &v);
  CHECK(text_is(v.subtitle, "fitted density over a histogram of 34 excesses"));
  fresh();
  gpd.threshold = 10;
  CHECK_STATUS(datamunge_stats_plot_gpd_diagnostics(ptrs, &gpd, data, 60, 10, periods, 3, 0.9, 1.0),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_gpd_diagnostics: need at least 5 exceedances");
  CHECK_STATUS(datamunge_stats_plot_gpd_diagnostics(ptrs, &gpd, data, 60, 0, periods, 3, 0.9, 1.0),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_gpd_diagnostics: per_period must be positive");
  /* Threshold choice: the NaN shape drops out of the stability panels. */
  for (i = 0; i < 3; ++i) {
    td[i].threshold = i, td[i].exceedances = 30 - 10 * (size_t)i;
    td[i].mean_excess = 1 + i, td[i].mean_excess_lower = i, td[i].mean_excess_upper = 2 + i;
    td[i].shape = i == 2 ? NAN : 0.1 * i, td[i].shape_lower = -1, td[i].shape_upper = 1;
    td[i].modified_scale = 2, td[i].modified_scale_lower = 1, td[i].modified_scale_upper = 3;
  }
  fresh();
  CHECK_OK(datamunge_stats_plot_threshold_choice(ptrs, td, 3));
  datamunge_plot_RPlot_view(plots[0], &v);
  CHECK(text_is(v.title, "Mean residual life") && text_is(v.x_label, "Threshold u"));
  CHECK(v.n_series == 3 && v.series[2].nx == 3 && v.series[2].y[2] == 3);
  datamunge_plot_RPlot_view(plots[1], &v);
  CHECK(text_is(v.y_label, "ξ(u)") && v.n_series == 3 && v.series[2].nx == 2);
  datamunge_plot_RPlot_view(plots[2], &v);
  CHECK(text_is(v.subtitle, "σ* = σ(u) − ξu, constant above it"));
  CHECK_STATUS(datamunge_stats_plot_threshold_choice(ptrs, td, 1), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_threshold_choice: need at least two thresholds");
  for (i = 0; i < 4; ++i) datamunge_plot_RPlot_free(plots[i]);
  return check_finish();
}
