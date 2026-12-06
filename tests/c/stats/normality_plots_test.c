/** @file normality_plots_test.c
 *  @brief Native envelope calibration, seeded sampling and plot layers.
 */
#include "../check.h"
#include <datamunge/stats/normality_plots.h>

static datamunge_status simulate(double* out, size_t n, void* state) {
  ++*(size_t*)state;
  for (size_t i = 0; i < n; ++i)
    out[i] = (double)i;
  return DATAMUNGE_OK;
}

static datamunge_status incomplete(double* out, size_t n, void* state) {
  (void)n;
  (void)state;
  out[0] = 0;
  return DATAMUNGE_OK;
}

static datamunge_status failure(double* out, size_t n, void* state) {
  (void)out; (void)n; (void)state;
  return datamunge_error(DATAMUNGE_IO_ERROR, "normal sampler failed");
}

int main(void) {
  const double reversed[] = {4, 1, 0, -1, -3};
  const double values[] = {-3, -1, 0, 1, 4};
  const datamunge_cvec_f64 x = {reversed + 4, 5, -1};
  const datamunge_cvec_f64 y = datamunge_cvec_f64_of(values, 5);
  datamunge_stats_NormalQqEnvelope e = {0}, again = {0};
  CHECK_OK(datamunge_stats_normal_qq_envelope(x, .95, 113, 42, NULL, NULL, &e));
  CHECK_OK(datamunge_stats_normal_qq_envelope(y, .95, 113, 42, NULL, NULL, &again));
  CHECK(e.size == 5 && again.size == 5);
  if (e.size != 5 || again.size != 5) return 1;
  double mean = 0;
  for (size_t i = 0; i < e.size; ++i) {
    mean += e.sample[i];
    CHECK(e.lower[i] <= e.upper[i]);
    CHECK(e.lower[i] == again.lower[i] && e.upper[i] == again.upper[i]);
    CHECK(e.sample[i] == again.sample[i] && e.theoretical[i] == again.theoretical[i]);
    if (i) CHECK(e.theoretical[i] > e.theoretical[i - 1]);
  }
  CHECK_NEAR(mean, 0, 1e-14);
  CHECK(e.coverage == again.coverage && e.outside == again.outside);
  datamunge_stats_NormalQqEnvelope_clear(&e);
  datamunge_stats_NormalQqEnvelope_clear(&again);

  size_t calls = 0;
  CHECK_OK(datamunge_stats_normal_qq_envelope(x, .95, 99, 1, simulate, &calls, &e));
  CHECK(calls == 198 && e.coverage == 1);
  CHECK(e.size == 5);
  if (e.size != 5) return 1;
  for (size_t i = 0; i < e.size; ++i)
    CHECK(e.lower[i] == e.upper[i]);
  datamunge_stats_NormalQqEnvelope_clear(&e);
  CHECK_STATUS(datamunge_stats_normal_qq_envelope(x, .95, 99, 1, incomplete, NULL, &e), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "normal_qq_envelope: simulated observations must be finite");
  CHECK(!e.size && !e.theoretical);
  CHECK_STATUS(datamunge_stats_normal_qq_envelope(x, .95, 99, 1, failure, NULL, &e), DATAMUNGE_IO_ERROR);
  CHECK_STR(datamunge_last_error(), "normal sampler failed");
  CHECK_STATUS(datamunge_stats_normal_qq_envelope(x, .95, 98, 1, NULL, NULL, &e), DATAMUNGE_INVALID_ARGUMENT);

  datamunge_plot_RPlot* plot = NULL;
  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  datamunge_plot_PlotBuilder builder = datamunge_plot_RPlot_builder(plot);
  CHECK_OK(datamunge_stats_plot_normality(&builder, x, .9, 113, 42, NULL, NULL));
  datamunge_plot_PlotView view;
  datamunge_plot_RPlot_view(plot, &view);
  CHECK(view.title.size == strlen("Normal Q-Q plot"));
  CHECK(view.subtitle.size > 17 && memcmp(view.subtitle.data, "Shapiro-Wilk W = ", 17) == 0);
  CHECK(view.n_series >= 4);
  CHECK(view.settings->has_y_limits);
  if (view.n_series)
    CHECK(view.series[0].kind == DATAMUNGE_PLOT_KIND_POLYGON);
  datamunge_plot_RPlot_free(plot);
  return check_finish();
}
