/* C tests for stats/simulation_plots.h. */
#include <datamunge/stats/simulation_plots.h>

#include <math.h>
#include <string.h>

#include "../check.h"

static int text_is(datamunge_text t, const char* s) { return t.size == strlen(s) && memcmp(t.data, s, t.size) == 0; }

int main(void) {
  const double v[4] = {1, 3, 5, 7}, bad[2] = {1, INFINITY};
  double n[4], mean[4], se[4];
  datamunge_stats_SimulationSeries s[1];
  datamunge_plot_RPlot* rp = NULL;
  datamunge_plot_PlotBuilder b;
  datamunge_plot_PlotView view;

  CHECK_OK(datamunge_stats_running_mean(v, 4, n, mean, se));
  CHECK(n[3] == 4 && mean[0] == 1 && mean[1] == 2 && mean[3] == 4 && se[0] == 0);
  /* sd of {1, 3} is sqrt(2); over sqrt(2) gives 1. */
  CHECK_NEAR(se[1], 1.0, 1e-15);
  CHECK_NEAR(se[3], sqrt(20.0 / 3.0) / 2.0, 1e-15);
  CHECK_STATUS(datamunge_stats_running_mean(v, 0, n, mean, se), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "running_mean: no values");
  CHECK_STATUS(datamunge_stats_running_mean(bad, 2, n, mean, se), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "running_mean: values must be finite");

  s[0].name = datamunge_text_of("a"), s[0].values = v, s[0].n_values = 4;
  {
    datamunge_stats_RunningMeanPlotOptions o;
    o.has_truth = true, o.truth = 4, o.z = 1.96, o.burn_in = 2, o.log_x = false;
    o.value_label = datamunge_text_of("estimate"), o.title = datamunge_text_of("Running mean");
    CHECK_OK(datamunge_plot_RPlot_create(&rp));
    b = datamunge_plot_RPlot_builder(rp);
    CHECK_OK(datamunge_stats_plot_running_mean(&b, s, 1, &o));
    datamunge_plot_RPlot_view(rp, &view);
    CHECK(text_is(view.title, "Running mean") && text_is(view.x_label, "draws"));
    CHECK(text_is(view.subtitle, "final \xc2\xb1 se (truth in band): a 4 \xc2\xb1 1.3 (67%)"));
    /* ribbon, mean line, truth line */
    CHECK(view.n_series == 3 && view.series[1].nx == 4 && text_is(view.series[2].label, "truth"));
    CHECK(view.settings->width == 900 && view.settings->height == 560);
    o.z = 0;
    CHECK_STATUS(datamunge_stats_plot_running_mean(&b, s, 1, &o), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "plot_running_mean: z must be positive");
    o.z = 1, o.burn_in = 9;
    CHECK_STATUS(datamunge_stats_plot_running_mean(&b, s, 1, &o), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "plot_running_mean: a series is shorter than the burn-in");
    CHECK_STATUS(datamunge_stats_plot_running_mean(&b, s, 0, &o), DATAMUNGE_INVALID_ARGUMENT);
    datamunge_plot_RPlot_free(rp);
  }
  {
    datamunge_stats_ReplicatePlotOptions o;
    o.has_truth = true, o.truth = 4, o.bins = 4, o.normal_fit = true;
    o.value_label = datamunge_text_of("outcome"), o.title = datamunge_text_of("Replicated outcomes");
    CHECK_OK(datamunge_plot_RPlot_create(&rp));
    b = datamunge_plot_RPlot_builder(rp);
    CHECK_OK(datamunge_stats_plot_replicates(&b, s, 1, &o));
    datamunge_plot_RPlot_view(rp, &view);
    CHECK(text_is(view.subtitle, "a: mean 4, sd 2.582, bias 0, RMSE 2.236"));
    /* bars, outline, normal curve, truth */
    CHECK(view.n_series == 4 && view.series[0].nx == 4 && view.series[1].nx == 10 && view.series[2].nx == 201);
    /* one value per bin of width 1.5: density 1 / (4 * 1.5) */
    CHECK_NEAR(view.series[0].y[2], 1.0 / 6.0, 1e-15);
    CHECK(view.settings->x_min == -0.5 && view.settings->x_max == 8.5);
    o.bins = 1;
    CHECK_STATUS(datamunge_stats_plot_replicates(&b, s, 1, &o), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "plot_replicates: need at least two bins");
    o.bins = 3, s[0].n_values = 1;
    CHECK_STATUS(datamunge_stats_plot_replicates(&b, s, 1, &o), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "plot_replicates: each series needs at least two values");
    s[0].values = bad, s[0].n_values = 2;
    CHECK_STATUS(datamunge_stats_plot_replicates(&b, s, 1, &o), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "plot_replicates: values must be finite");
    datamunge_plot_RPlot_free(rp);
  }
  return check_finish();
}
