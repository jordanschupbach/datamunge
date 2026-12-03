/* C tests for datamunge/stats/capability_plots.h. */
#include <datamunge/plot/plot.h>
#include <datamunge/stats/capability_plots.h>

#include <math.h>
#include <string.h>

#include "../check.h"

static int text_is(datamunge_text t, const char* s) { return t.size == strlen(s) && memcmp(t.data, s, t.size) == 0; }

int main(void) {
  double values[20];
  const size_t sizes[5] = {4, 4, 4, 4, 4};
  datamunge_stats_CapabilityOptions o = {NAN, NAN, NAN, DATAMUNGE_STATS_WITHIN_SIGMA_POOLED_SD, 2, 0, 0.95};
  datamunge_plot_RPlot *h = NULL, *ip = NULL;
  datamunge_plot_PlotBuilder bh, bi;
  datamunge_plot_PlotView v;
  size_t i;
  for (i = 0; i < 20; ++i) values[i] = 10 + 0.1 * (double)((i * 7) % 11) - 0.5;
  CHECK_OK(datamunge_plot_RPlot_create(&h));
  CHECK_OK(datamunge_plot_RPlot_create(&ip));
  bh = datamunge_plot_RPlot_builder(h);
  bi = datamunge_plot_RPlot_builder(ip);
  CHECK_STATUS(datamunge_stats_plot_process_capability(&bh, &bi, values, sizes, 5, &o, datamunge_text_of(""), 1.33),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_process_capability: need at least one specification limit");
  o.lsl = 8, o.usl = 12;
  CHECK_OK(datamunge_stats_plot_process_capability(&bh, &bi, values, sizes, 5, &o, datamunge_text_of(""), 1.33));
  datamunge_plot_RPlot_view(h, &v);
  CHECK(text_is(v.title, "Process capability"));
  CHECK(text_is(v.x_label, "Measurement"));
  CHECK(v.n_ablines == 3); /* LSL, USL and the midpoint target */
  CHECK(v.settings->has_x_limits && v.settings->x_min < 8 && v.settings->x_max > 12);
  datamunge_plot_RPlot_view(ip, &v);
  CHECK(text_is(v.title, "Capability indices"));
  CHECK(v.n_y_tick_labels == 5 && text_is(v.y_tick_labels[0], "Cpm") && text_is(v.y_tick_labels[4], "Cp"));
  CHECK(v.n_ablines == 2 && v.ablines[0].value == 1.33);
  CHECK(v.subtitle.size > 4 && memcmp(v.subtitle.data, "95% intervals against 1.33", 26) == 0);
  datamunge_plot_RPlot_free(h);
  datamunge_plot_RPlot_free(ip);
  return check_finish();
}
