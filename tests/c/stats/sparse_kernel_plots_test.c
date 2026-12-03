/* C tests for stats/sparse_kernel_plots.h. */
#include <datamunge/stats/sparse_kernel_plots.h>

#include "../check.h"

static int text_is(datamunge_text t, const char* s) { return t.size == strlen(s) && memcmp(t.data, s, t.size) == 0; }

int main(void) {
  const double x[3] = {0, 1, 2}, y[3] = {0, 1, 0}, grid[3] = {0, 1, 2}, mean[3] = {0, 0.9, 0}, sd[3] = {0.1, 0.1, 0.1};
  const double w[3] = {0, 2.5, 0}, bad_grid[3] = {0, 1, 1}, bad_sd[3] = {0.1, -1, 0.1};
  const char retained[3] = {0, 1, 0};
  datamunge_stats_RelevanceFitOptions o = {NULL, 0, NULL, 0, 1.96, {"relevance vectors", 17}, {"x", 1}, {"y", 1}};
  datamunge_plot_RPlot *top = NULL, *bottom = NULL;
  datamunge_plot_PlotBuilder bt, bb;
  datamunge_plot_PlotView v;

  CHECK_OK(datamunge_plot_RPlot_create(&top));
  CHECK_OK(datamunge_plot_RPlot_create(&bottom));
  bt = datamunge_plot_RPlot_builder(top), bb = datamunge_plot_RPlot_builder(bottom);
  CHECK_OK(datamunge_stats_plot_relevance_fit(&bt, NULL, x, 3, y, 3, grid, 3, mean, 3, sd, 3, retained, 3, &o));
  datamunge_plot_RPlot_view(top, &v);
  CHECK(text_is(v.title, "Sparse kernel fit"));
  CHECK(text_is(v.subtitle, "1 of 3 points retained; 0 outside the \xc2\xb1" "1.96 sd band"));
  CHECK(v.n_series == 6); /* band, mean, data, three rings */
  CHECK(text_is(v.series[3].label, "relevance vectors") && v.series[3].nx == 1 && v.series[3].x[0] == 1);
  CHECK_NEAR(v.settings->x_min, -0.06, 1e-15);
  CHECK_NEAR(v.settings->x_max, 2.06, 1e-15);
  datamunge_plot_RPlot_free(top);

  CHECK_OK(datamunge_plot_RPlot_create(&top));
  bt = datamunge_plot_RPlot_builder(top);
  o.weights = w, o.n_weights = 3, o.z = 0.5;
  CHECK_OK(datamunge_stats_plot_relevance_fit(&bt, &bb, x, 3, y, 3, grid, 3, mean, 3, sd, 3, retained, 3, &o));
  datamunge_plot_RPlot_view(top, &v);
  CHECK(text_is(v.subtitle, "1 of 3 points retained; 1 outside the \xc2\xb1" "0.5 sd band"));
  datamunge_plot_RPlot_view(bottom, &v);
  CHECK(text_is(v.title, "Weights of the retained basis functions") && text_is(v.y_label, "weight"));
  CHECK(v.n_series == 2 && v.n_ablines == 1 && v.series[1].y[0] == 2.5);

  CHECK_STATUS(datamunge_stats_plot_relevance_fit(&bt, NULL, x, 3, y, 3, grid, 3, mean, 3, sd, 3, retained, 3, &o),
               DATAMUNGE_INVALID_ARGUMENT);
  o.n_weights = 0;
  CHECK_STATUS(datamunge_stats_plot_relevance_fit(&bt, NULL, x, 3, y, 2, grid, 3, mean, 3, sd, 3, retained, 3, &o),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_relevance_fit: x, y and retained must match");
  CHECK_STATUS(datamunge_stats_plot_relevance_fit(&bt, NULL, x, 3, y, 3, grid, 3, mean, 2, sd, 3, retained, 3, &o),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_relevance_fit: mean and sd must match the grid");
  CHECK_STATUS(datamunge_stats_plot_relevance_fit(&bt, NULL, x, 3, y, 3, bad_grid, 3, mean, 3, sd, 3, retained, 3, &o),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_relevance_fit: grid must increase");
  CHECK_STATUS(datamunge_stats_plot_relevance_fit(&bt, NULL, x, 3, y, 3, grid, 3, mean, 3, bad_sd, 3, retained, 3, &o),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_relevance_fit: sd must be non-negative");
  o.truth = mean, o.n_truth = 2;
  CHECK_STATUS(datamunge_stats_plot_relevance_fit(&bt, NULL, x, 3, y, 3, grid, 3, mean, 3, sd, 3, retained, 3, &o),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_relevance_fit: truth must match the grid");
  datamunge_plot_RPlot_free(top);
  datamunge_plot_RPlot_free(bottom);
  return check_finish();
}
