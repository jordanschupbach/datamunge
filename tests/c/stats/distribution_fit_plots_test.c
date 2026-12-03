/* Tests for distribution_fit_plots.h: the four goodness-of-fit panels of a uniform law. */
#include <datamunge/stats/distribution_fit_plots.h>

#include <datamunge/plot/plot.h>

#include "../check.h"

#include <math.h>
#include <string.h>

static int text_is(datamunge_text t, const char* s) { return t.size == strlen(s) && memcmp(t.data, s, t.size) == 0; }

static int calls;

static datamunge_status updf(double x, double* out, void* user) {
  (void)user;
  ++calls;
  *out = x >= 0 && x <= 1 ? 1.0 : 0.0;
  return DATAMUNGE_OK;
}
static datamunge_status ucdf(double x, double* out, void* user) {
  (void)user;
  ++calls;
  *out = x < 0 ? 0.0 : x > 1 ? 1.0 : x;
  return DATAMUNGE_OK;
}
static datamunge_status uquantile(double p, double* out, void* user) {
  int* fail_after = (int*)user;
  ++calls;
  if (fail_after && calls > *fail_after) return datamunge_error(DATAMUNGE_DOMAIN_ERROR, "quantile failed");
  *out = p;
  return DATAMUNGE_OK;
}

int main(void) {
  const double data[10] = {0.05, 0.95, 0.15, 0.85, 0.25, 0.75, 0.35, 0.65, 0.45, 0.55};
  datamunge_stats_ContinuousLaw law = {updf, ucdf, uquantile, NULL};
  datamunge_plot_RPlot* plots[4];
  datamunge_plot_PlotBuilder b[4];
  datamunge_plot_PlotBuilder* ptrs[4];
  datamunge_plot_PlotView v;
  int i, fail_after = 305;
  for (i = 0; i < 4; ++i) {
    CHECK_OK(datamunge_plot_RPlot_create(&plots[i]));
    b[i] = datamunge_plot_RPlot_builder(plots[i]);
    ptrs[i] = &b[i];
  }
  calls = 0;
  CHECK_OK(datamunge_stats_plot_distribution_fit(ptrs, data, 10, &law, datamunge_text_of("uniform"), 5));
  CHECK(calls == 300 + 2 * 10 + 300);
  datamunge_plot_RPlot_view(plots[0], &v);
  CHECK(text_is(v.title, "Density"));
  CHECK(text_is(v.subtitle, "uniform over a histogram of 10 observations"));
  /* Five bins of two observations each: height 2 / (10 * 0.18). */
  CHECK(v.n_series == 6);
  CHECK_NEAR(v.series[0].y[2], 2.0 / (10 * 0.18), 1e-12);
  datamunge_plot_RPlot_view(plots[1], &v);
  CHECK(text_is(v.x_label, "uniform quantile"));
  /* Sorted sample against (i + 1/2)/n: exact for this sample. */
  CHECK(v.n_series == 2 && v.series[1].nx == 10 && v.series[1].x[0] == 0.05 && v.series[1].y[0] == 0.05);
  datamunge_plot_RPlot_view(plots[2], &v);
  CHECK(text_is(v.title, "P-P plot") && v.settings->x_max == 1.0);
  datamunge_plot_RPlot_view(plots[3], &v);
  CHECK(text_is(v.subtitle, "Kolmogorov-Smirnov distance 0.050"));
  CHECK(v.n_series == 2 && v.series[0].nx == 22 && text_is(v.series[1].label, "uniform"));
  for (i = 0; i < 4; ++i) {
    datamunge_plot_RPlot_free(plots[i]);
    CHECK_OK(datamunge_plot_RPlot_create(&plots[i]));
    b[i] = datamunge_plot_RPlot_builder(plots[i]);
  }
  /* A failing callback stops the plot with its status. */
  law.user = &fail_after;
  calls = 0;
  CHECK_STATUS(datamunge_stats_plot_distribution_fit(ptrs, data, 10, &law, datamunge_text_of("u"), 0),
               DATAMUNGE_DOMAIN_ERROR);
  CHECK_STR(datamunge_last_error(), "quantile failed");
  CHECK(calls == 307);
  CHECK_STATUS(datamunge_stats_plot_distribution_fit(ptrs, data, 4, &law, datamunge_text_of("u"), 0),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_distribution_fit: need at least 5 observations");
  law.cdf = NULL;
  CHECK_STATUS(datamunge_stats_plot_distribution_fit(ptrs, data, 10, &law, datamunge_text_of("u"), 0),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_distribution_fit: law needs pdf, cdf and quantile");
  law.cdf = ucdf;
  {
    double bad[10];
    memcpy(bad, data, sizeof bad);
    bad[3] = INFINITY;
    CHECK_STATUS(datamunge_stats_plot_distribution_fit(ptrs, bad, 10, &law, datamunge_text_of("u"), 0),
                 DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "plot_distribution_fit: observations must be finite");
  }
  for (i = 0; i < 4; ++i) datamunge_plot_RPlot_free(plots[i]);
  return check_finish();
}
