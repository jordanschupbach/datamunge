/* C tests for datamunge/stats/bart_plots.h. */
#include <datamunge/plot/plot.h>
#include <datamunge/stats/bart_plots.h>

#include <math.h>
#include <string.h>

#include "../check.h"

static int text_is(datamunge_text t, const char* s) { return t.size == strlen(s) && memcmp(t.data, s, t.size) == 0; }

static datamunge_plot_RPlot* fresh(datamunge_plot_PlotBuilder* b) {
  datamunge_plot_RPlot* p = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&p));
  *b = datamunge_plot_RPlot_builder(p);
  return p;
}

static void test_check(void) {
  const size_t dep[1] = {2};
  CHECK_OK(datamunge_stats_plot_bart_check(3, 3, 2, dep, 1, 3));
  CHECK_STATUS(datamunge_stats_plot_bart_check(3, 2, 2, NULL, 0, 3), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_bart: one name per predictor");
  CHECK_STATUS(datamunge_stats_plot_bart_check(3, 3, 1, NULL, 0, 3), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_bart: need at least 2 grid points");
  CHECK_STATUS(datamunge_stats_plot_bart_check(2, 2, 2, dep, 1, 2), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_bart: predictor index out of range");
  CHECK_STATUS(datamunge_stats_plot_bart_check(3, 3, 2, NULL, 0, 4), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_bart: x does not match the model's predictors");
}

static void test_panels(void) {
  const double sigma[4] = {1, 2, 3, 4};
  const size_t leaves[5] = {1, 2, 2, 3, 2};
  const double splits[4] = {1, 3, 2, 2}; /* 2 draws x 2 predictors */
  const datamunge_text names[2] = {{"a", 1}, {"b", 1}};
  datamunge_plot_PlotBuilder b;
  datamunge_plot_PlotView v;
  datamunge_plot_RPlot* p = fresh(&b);
  CHECK_OK(datamunge_stats_plot_bart_noise_sd(&b, sigma, 4));
  datamunge_plot_RPlot_view(p, &v);
  CHECK(text_is(v.title, "Residual SD") && text_is(v.x_label, "\xcf\x83"));
  CHECK(text_is(v.subtitle, "mean 2.5; 95% interval [1.07, 3.92]; 4 draws"));
  CHECK(v.n_ablines == 1 && v.ablines[0].value == 2.5);
  datamunge_plot_RPlot_free(p);
  p = fresh(&b);
  CHECK_OK(datamunge_stats_plot_bart_tree_sizes(&b, leaves, 5));
  datamunge_plot_RPlot_view(p, &v);
  CHECK(text_is(v.subtitle, "mean 2.00 leaves per tree"));
  CHECK(v.n_series >= 1);
  CHECK(v.settings->x_max == 3.7);
  datamunge_plot_RPlot_free(p);
  p = fresh(&b);
  CHECK_OK(datamunge_stats_plot_bart_inclusion(&b, datamunge_cmat_f64_of(splits, 2, 2), names, 2));
  datamunge_plot_RPlot_view(p, &v);
  CHECK(v.n_y_tick_labels == 2 && text_is(v.y_tick_labels[0], "b") && text_is(v.y_tick_labels[1], "a"));
  CHECK(v.n_ablines == 1 && v.ablines[0].value == 0.5);
  datamunge_plot_RPlot_free(p);
  CHECK_STATUS(datamunge_stats_plot_bart_noise_sd(&b, sigma, 0), DATAMUNGE_INVALID_ARGUMENT);
}

static void test_dependence(void) {
  const double x[6] = {0, 9, 1, 9, 0, 9}; /* 3 rows x 2 cols; column 0 has values {0, 1} */
  double grid[8], query[12], draws[4];
  size_t g = 0, i;
  int banded = 1;
  datamunge_plot_PlotBuilder b;
  datamunge_plot_PlotView v;
  datamunge_plot_RPlot* p;
  CHECK_OK(datamunge_stats_bart_dependence_grid(datamunge_cmat_f64_of(x, 3, 2), 0, 5, grid, &g, &banded));
  CHECK(g == 2 && grid[0] == 0 && grid[1] == 1 && banded == 0);
  datamunge_stats_bart_dependence_query(datamunge_cmat_f64_of(x, 3, 2), 0, grid, g, query);
  CHECK(query[0] == 0 && query[1] == 9 && query[6] == 1 && query[8] == 1);
  CHECK_OK(datamunge_stats_bart_dependence_grid(datamunge_cmat_f64_of(x, 3, 2), 1, 5, grid, &g, &banded));
  CHECK(g == 1 && grid[0] == 9);
  /* 1 draw over g = 2 grid points of 2 rows each. */
  for (i = 0; i < 4; ++i) draws[i] = (double)i;
  grid[0] = 0, grid[1] = 1;
  p = fresh(&b);
  CHECK_OK(datamunge_stats_plot_bart_dependence(&b, grid, 2, 0, datamunge_cmat_f64_of(draws, 1, 4), 2, datamunge_text_of("age")));
  datamunge_plot_RPlot_view(p, &v);
  CHECK(text_is(v.title, "Partial dependence: age") && text_is(v.x_label, "age"));
  CHECK(text_is(v.subtitle, "posterior mean and 95% band; range of the mean 2"));
  datamunge_plot_RPlot_free(p);
}

int main(void) {
  test_check();
  test_panels();
  test_dependence();
  return check_finish();
}
