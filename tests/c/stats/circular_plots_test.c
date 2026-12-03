/* Tests for circular_plots.h: the circular kernel density and the rose / density panels. */
#include <datamunge/stats/circular_plots.h>

#include <datamunge/plot/plot.h>

#include "../check.h"

#include <math.h>
#include <string.h>

static int text_is(datamunge_text t, const char* s) { return t.size == strlen(s) && memcmp(t.data, s, t.size) == 0; }
static int text_starts(datamunge_text t, const char* s) { return t.size >= strlen(s) && memcmp(t.data, s, strlen(s)) == 0; }

int main(void) {
  const double pi = 3.141592653589793;
  const double two[2] = {0.0, pi}, at[2] = {0.0, pi / 2};
  const double clustered[4] = {0.1, 0.2, 0.3, 0.2};
  double out[2], conc = 0;
  datamunge_plot_RPlot* plots[2];
  datamunge_plot_PlotBuilder b[2];
  datamunge_plot_PlotBuilder* ptrs[2];
  datamunge_plot_PlotView v;
  datamunge_stats_CircularPlotOptions o = datamunge_stats_CircularPlotOptions_default();
  int i;
  CHECK(o.bins == 24 && isnan(o.kernel_concentration) && o.confidence == 0.95 && !o.compass && o.von_mises);
  /* Kernel sum over {0, pi}: (exp(0) + exp(-2 nu)) / (2 pi n I0(nu)) at 0 with nu = 1. */
  CHECK_OK(datamunge_stats_circular_kde(two, 2, at, 2, 1.0, out));
  CHECK_NEAR(out[0], (1 + exp(-2.0)) / (4 * pi * 1.2660658777520082 * exp(-1.0)), 1e-14);
  CHECK_NEAR(out[1], 2 * exp(-1.0) / (4 * pi * 1.2660658777520082 * exp(-1.0)), 1e-14);
  CHECK_STATUS(datamunge_stats_circular_kde(two, 2, at, 2, 0.0, out), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "circular_kde: concentration must be positive");
  CHECK_STATUS(datamunge_stats_circular_kde(two, 0, at, 2, 1.0, out), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_OK(datamunge_stats_circular_kde_concentration(clustered, 4, &conc));
  CHECK(conc > 0 && isfinite(conc));
  CHECK_STATUS(datamunge_stats_circular_kde_concentration(clustered, 1, &conc), DATAMUNGE_INVALID_ARGUMENT);

  for (i = 0; i < 2; ++i) {
    CHECK_OK(datamunge_plot_RPlot_create(&plots[i]));
    b[i] = datamunge_plot_RPlot_builder(plots[i]);
    ptrs[i] = &b[i];
  }
  o.bins = 4;
  o.kernel_concentration = 2;
  o.von_mises = false;
  CHECK_OK(datamunge_stats_plot_circular(ptrs, clustered, 4, &o));
  datamunge_plot_RPlot_view(plots[0], &v);
  CHECK(text_is(v.title, "Rose diagram"));
  CHECK(text_starts(v.subtitle, "4 sectors, area ∝ count (largest 4); mean 11°, R = 1.00"));
  /* Reference circle, then the one occupied sector at full radius. */
  CHECK(v.series[1].kind == DATAMUNGE_PLOT_KIND_POLYGON && v.series[1].nx == 14 && v.series[1].filled);
  CHECK_NEAR(v.series[1].x[13], cos(pi / 2), 1e-12);
  CHECK(v.settings->hide_axes && !v.settings->show_grid && v.settings->x_max == 1.4);
  datamunge_plot_RPlot_view(plots[1], &v);
  CHECK(text_is(v.title, "Circular density"));
  CHECK(text_is(v.subtitle, "radius 1 + density / max; n = 4"));
  CHECK(text_is(v.series[1].label, "kernel density (ν = 2)") && v.series[1].nx == 361);
  CHECK(v.settings->x_min == -2.45);
  for (i = 0; i < 2; ++i) {
    datamunge_plot_RPlot_free(plots[i]);
    CHECK_OK(datamunge_plot_RPlot_create(&plots[i]));
    b[i] = datamunge_plot_RPlot_builder(plots[i]);
  }
  /* Defaults: von Mises overlay in the subtitle. */
  CHECK_OK(datamunge_stats_plot_circular(ptrs, clustered, 4, NULL));
  datamunge_plot_RPlot_view(plots[1], &v);
  CHECK(text_starts(v.subtitle, "radius 1 + density / max; red dashed: von Mises κ = "));
  CHECK_STATUS(datamunge_stats_plot_circular(ptrs, clustered, 1, NULL), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_circular: need at least 2 angles");
  o.bins = 0;
  CHECK_STATUS(datamunge_stats_plot_circular(ptrs, clustered, 4, &o), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_circular: zero bins");
  for (i = 0; i < 2; ++i) datamunge_plot_RPlot_free(plots[i]);
  return check_finish();
}
