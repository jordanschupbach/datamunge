/* C tests for datamunge/stats/gage_plots.h. */
#include <datamunge/plot/plot.h>
#include <datamunge/stats/gage_plots.h>

#include <math.h>
#include <string.h>

#include "../check.h"

static int text_is(datamunge_text t, const char* s) { return t.size == strlen(s) && memcmp(t.data, s, t.size) == 0; }

int main(void) {
  double v[24];
  const datamunge_stats_GageOptions o = {NAN, 6, 0.25};
  datamunge_plot_RPlot* p[4];
  datamunge_plot_PlotBuilder b[4];
  datamunge_plot_PlotView view;
  const datamunge_text one = datamunge_text_of("x");
  size_t i, part, op, r;
  for (part = 0; part < 4; ++part)
    for (op = 0; op < 3; ++op)
      for (r = 0; r < 2; ++r) v[(part * 3 + op) * 2 + r] = 10 + (double)part + 0.1 * (double)op + 0.01 * (double)r;
  for (i = 0; i < 4; ++i) {
    CHECK_OK(datamunge_plot_RPlot_create(&p[i]));
    b[i] = datamunge_plot_RPlot_builder(p[i]);
  }
  CHECK_OK(datamunge_stats_plot_gage_rr(&b[0], &b[1], &b[2], &b[3], v, 24, 4, 3, 2, &o, NULL, 0, datamunge_text_of("")));
  datamunge_plot_RPlot_view(p[0], &view);
  CHECK(text_is(view.title, "Components of variation"));
  CHECK(view.n_x_tick_labels == 4 && text_is(view.x_tick_labels[0], "Gage R&R"));
  CHECK(view.n_ablines == 2);
  datamunge_plot_RPlot_view(p[1], &view);
  CHECK(view.n_series == 24 + 2 && text_is(view.y_label, "Measurement"));
  datamunge_plot_RPlot_view(p[2], &view);
  CHECK(view.n_x_tick_labels == 3 && text_is(view.x_tick_labels[1], "Operator B"));
  datamunge_plot_RPlot_view(p[3], &view);
  CHECK(view.n_series == 6 && text_is(view.series[0].label, "Operator A"));
  CHECK_STATUS(datamunge_stats_plot_gage_rr(&b[0], &b[1], &b[2], &b[3], v, 24, 4, 3, 2, &o, &one, 1,
                                            datamunge_text_of("")),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_gage_rr: one name per operator");
  for (i = 0; i < 4; ++i) datamunge_plot_RPlot_free(p[i]);
  return check_finish();
}
