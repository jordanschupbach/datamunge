/* C tests for datamunge/stats/acceptance_plots.h. */
#include <datamunge/plot/plot.h>
#include <datamunge/stats/acceptance_plots.h>

#include <math.h>
#include <string.h>

#include "../check.h"

static int text_is(datamunge_text t, const char* s) { return t.size == strlen(s) && memcmp(t.data, s, t.size) == 0; }

int main(void) {
  const datamunge_stats_AttributePlan single = {50, 1};
  const datamunge_stats_DoublePlan dp = {32, 0, 2, 32, 1};
  datamunge_stats_AcceptancePlotOptions o = {1000, 0.01, 0.05, NAN, 0.10, NAN, DATAMUNGE_STATS_SAMPLING_BINOMIAL};
  datamunge_plot_RPlot* p[4];
  datamunge_plot_PlotBuilder b[4];
  datamunge_plot_PlotView v;
  size_t i;
  for (i = 0; i < 4; ++i) {
    CHECK_OK(datamunge_plot_RPlot_create(&p[i]));
    b[i] = datamunge_plot_RPlot_builder(p[i]);
  }
  CHECK_OK(datamunge_stats_plot_acceptance_sampling(&b[0], &b[1], &b[2], &b[3], single, &dp, &o));
  datamunge_plot_RPlot_view(p[0], &v);
  CHECK(text_is(v.title, "Operating characteristic"));
  CHECK(v.n_series == 3 && text_is(v.series[0].label, "single n=50, c=1"));
  CHECK(text_is(v.series[1].label, "double (32,0,2; 32,1)"));
  CHECK(v.series[0].ny == 301 && v.series[0].y[0] == 1.0);
  CHECK(v.subtitle.size > 20 && memcmp(v.subtitle.data, "P(accept) at AQL 0.01: 0.9", 26) == 0);
  CHECK(v.settings->x_max > 0 && v.settings->x_max <= 1);
  datamunge_plot_RPlot_view(p[2], &v);
  CHECK(text_is(v.subtitle, "rejected lots screened; lot size 1000"));
  CHECK(v.n_ablines == 1 && v.ablines[0].value == 1000);
  datamunge_plot_RPlot_view(p[3], &v);
  CHECK(v.subtitle.size > 24 && memcmp(v.subtitle.data, "single plan: always 50; double: 32.0 to", 39) == 0);
  o.model = DATAMUNGE_STATS_SAMPLING_HYPERGEOMETRIC;
  CHECK_STATUS(datamunge_stats_plot_acceptance_sampling(&b[0], &b[1], &b[2], &b[3], single, NULL, &o),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_acceptance_sampling: use the binomial or Poisson model");
  o.model = DATAMUNGE_STATS_SAMPLING_POISSON, o.lot_size = 40;
  CHECK_STATUS(datamunge_stats_plot_acceptance_sampling(&b[0], &b[1], &b[2], &b[3], single, NULL, &o),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_acceptance_sampling: lot size smaller than the sample");
  o.lot_size = 1000, o.max_quality = -1;
  CHECK_STATUS(datamunge_stats_plot_acceptance_sampling(&b[0], &b[1], &b[2], &b[3], single, NULL, &o),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_acceptance_sampling: maximum quality must be positive");
  for (i = 0; i < 4; ++i) datamunge_plot_RPlot_free(p[i]);
  return check_finish();
}
