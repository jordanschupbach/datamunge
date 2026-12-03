/* C tests for stats/sprt_plots.h. */
#include <datamunge/stats/sprt_plots.h>

#include <math.h>
#include <string.h>

#include "../check.h"

static int text_is(datamunge_text t, const char* s) { return t.size == strlen(s) && memcmp(t.data, s, t.size) == 0; }

int main(void) {
  /* Wald boundaries: a = log(beta / (1 - alpha)), b = log((1 - beta) / alpha). */
  const double up[3] = {2, 2, 2}, down[2] = {-3, -3}, mid[2] = {0.1, -0.1}, bad[2] = {1, NAN};
  datamunge_cvec_f64 paths[3];
  datamunge_plot_RPlot* rp = NULL;
  datamunge_plot_PlotBuilder b;
  datamunge_plot_PlotView v;
  paths[0] = datamunge_cvec_f64_of(up, 3);
  paths[1] = datamunge_cvec_f64_of(down, 2);
  paths[2] = datamunge_cvec_f64_of(mid, 2);
  CHECK_OK(datamunge_plot_RPlot_create(&rp));
  b = datamunge_plot_RPlot_builder(rp);
  CHECK_OK(datamunge_stats_plot_sprt(&b, 0.05, 0.2, paths, 3));
  datamunge_plot_RPlot_view(rp, &v);
  CHECK(text_is(v.title, "Sequential probability ratio test"));
  /* b = log(16) = 2.77: path 0 stops after 2 steps (llr 4), path 1 after 1 step (-3 < log(0.2/0.95)). */
  CHECK(text_is(v.subtitle,
                "1 of 3 accept H1 (mean 2 observations), 1 accept H0 (mean 1 observations), 1 undecided"));
  CHECK(text_is(v.series[2].label, "accept H1: log LR \xe2\x89\xa5 2.77"));
  CHECK(text_is(v.series[3].label, "accept H0: log LR \xe2\x89\xa4 -1.56"));
  /* 2 bands, 2 boundaries, paths 2 and 1, path 0, red and blue stops, path 0's stop (the 0 line is an abline) */
  CHECK(v.n_series == 10);
  CHECK(v.series[6].nx == 3 && v.series[6].y[2] == 4 && v.series[6].stroke_width == 2.2);
  CHECK(v.series[7].nx == 1 && v.series[7].x[0] == 2 && v.series[7].marker_size == 2.5);
  CHECK(v.series[8].nx == 1 && v.series[8].y[0] == -3);
  CHECK(v.series[9].nx == 1 && v.series[9].marker_size == 5.5);
  CHECK(v.settings->has_x_limits && v.settings->x_max == 2);
  datamunge_plot_RPlot_free(rp);

  CHECK_OK(datamunge_plot_RPlot_create(&rp));
  b = datamunge_plot_RPlot_builder(rp);
  CHECK_STATUS(datamunge_stats_plot_sprt(&b, 0.05, 0.2, paths, 0), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_sprt: need at least one path");
  paths[1] = datamunge_cvec_f64_of(bad, 2);
  CHECK_STATUS(datamunge_stats_plot_sprt(&b, 0.05, 0.2, paths, 2), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_sprt: NaN increment");
  CHECK_STATUS(datamunge_stats_plot_sprt(&b, 0, 0.2, paths, 1), DATAMUNGE_INVALID_ARGUMENT);
  datamunge_plot_RPlot_view(rp, &v);
  CHECK(v.n_series == 0);
  datamunge_plot_RPlot_free(rp);
  return check_finish();
}
