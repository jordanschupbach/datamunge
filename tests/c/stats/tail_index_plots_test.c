/* C tests for stats/tail_index_plots.h. */
#include <datamunge/stats/tail_index_plots.h>

#include "../check.h"

static int text_is(datamunge_text t, const char* s) { return t.size == strlen(s) && memcmp(t.data, s, t.size) == 0; }

int main(void) {
  datamunge_plot_RPlot* plot = NULL;
  datamunge_plot_PlotBuilder b;
  datamunge_plot_PlotView v;
  double data[200];
  datamunge_stats_TailIndexMethod methods[3] = {DATAMUNGE_STATS_TAIL_INDEX_HILL, DATAMUNGE_STATS_TAIL_INDEX_MOMENT,
                                                DATAMUNGE_STATS_TAIL_INDEX_PICKANDS};
  size_t i;
  for (i = 0; i < 200; ++i) data[i] = pow((double)(i + 1) / 201.0, -0.5); /* Pareto quantiles, xi = 0.5 */

  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  b = datamunge_plot_RPlot_builder(plot);
  CHECK_OK(datamunge_stats_plot_tail_index(&b, data, 200, 10, 60, methods, 3, 0.95, 0.5));
  datamunge_plot_RPlot_view(plot, &v);
  CHECK(text_is(v.title, "Extreme value index against k"));
  CHECK(text_is(v.subtitle, "200 observations; 95% pointwise bands (ignore bias); dashed: \xce\xbe = 0.5"));
  /* band + line per method, then the dashed reference */
  CHECK(v.n_series == 7);
  CHECK(v.series[0].kind == DATAMUNGE_PLOT_KIND_POLYGON && v.series[0].filled);
  CHECK(text_is(v.series[1].label, "Hill") && v.series[1].nx == 51 && v.series[1].stroke_width == 2.4);
  CHECK(text_is(v.series[3].label, "moment"));
  CHECK(text_is(v.series[5].label, "Pickands") && v.series[5].nx == 41); /* k <= n / 4 = 50 */
  CHECK(v.series[4].color.alpha == 0.10);
  CHECK(v.series[6].kind == DATAMUNGE_PLOT_KIND_SEGMENT && v.series[6].nx == 2 * 20);
  CHECK(v.settings->x_min == 10 && v.settings->x_max == 60);
  CHECK(v.settings->y_min < 0.5 && v.settings->y_max > 0.5);
  datamunge_plot_RPlot_free(plot);

  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  b = datamunge_plot_RPlot_builder(plot);
  CHECK_STATUS(datamunge_stats_plot_tail_index(&b, data, 200, 10, 60, methods, 0, 0.95, NAN),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_tail_index: need at least one method");
  CHECK_STATUS(datamunge_stats_plot_tail_index(&b, data, 200, 100, 120, methods + 2, 1, 0.95, NAN),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_tail_index: no estimates in the k range");
  CHECK_OK(datamunge_stats_plot_tail_index(&b, data, 200, 10, 30, methods, 1, 0.9, NAN));
  datamunge_plot_RPlot_view(plot, &v);
  CHECK(text_is(v.subtitle, "200 observations; 90% pointwise bands (ignore bias)"));
  CHECK(v.n_series == 2);
  datamunge_plot_RPlot_free(plot);
  return check_finish();
}
