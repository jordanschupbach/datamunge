/* C tests for stats/test_reference_plots.h. */
#include <datamunge/stats/test_reference_plots.h>

#include "../check.h"

static int text_is(datamunge_text t, const char* s) { return t.size == strlen(s) && memcmp(t.data, s, t.size) == 0; }

int main(void) {
  datamunge_plot_RPlot* plot = NULL;
  datamunge_plot_PlotBuilder b;
  datamunge_plot_PlotView v;
  datamunge_stats_NullReference r;
  double support[3] = {0, 1, 2}, mass[3] = {0.25, 0.5, 0.25};

  datamunge_stats_null_reference_standard_normal(&r);
  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  b = datamunge_plot_RPlot_builder(plot);
  CHECK_OK(datamunge_stats_test_reference_plot(&b, &r, 1.0, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, 0.05,
                                               datamunge_text_of("z")));
  datamunge_plot_RPlot_view(plot, &v);
  CHECK(text_is(v.title, "Null distribution and rejection region"));
  CHECK(text_is(v.subtitle, "observed 1, p = 0.317; reject at 5% if \xe2\x89\xa4 -1.96 or \xe2\x89\xa5 1.96"));
  CHECK(text_is(v.x_label, "z"));
  CHECK(text_is(v.y_label, "Null density"));
  /* two shaded tails, the density curve; the statistic is a reference line */
  CHECK(v.n_series == 3);
  CHECK(v.series[0].kind == DATAMUNGE_PLOT_KIND_POLYGON && v.series[0].nx == 122);
  CHECK(v.series[2].kind == DATAMUNGE_PLOT_KIND_LINE && v.series[2].nx == 400);
  CHECK(v.n_ablines == 1 && v.ablines[0].vertical && v.ablines[0].value == 1.0);
  CHECK_NEAR(v.settings->y_max, 1.2 / sqrt(2 * 3.14159265358979323846), 1e-4);
  datamunge_plot_RPlot_free(plot);

  /* discrete reference: spikes split by the region */
  r.family = DATAMUNGE_STATS_NULL_REFERENCE_DISCRETE;
  r.support = support, r.support_size = 3, r.mass = mass, r.mass_size = 3, r.symmetric = 1;
  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  b = datamunge_plot_RPlot_builder(plot);
  CHECK_OK(datamunge_stats_test_reference_plot(&b, &r, 2.0, DATAMUNGE_STATS_ALTERNATIVE_GREATER, 0.3,
                                               datamunge_text_of("S")));
  datamunge_plot_RPlot_view(plot, &v);
  CHECK(text_is(v.y_label, "Null probability"));
  CHECK(v.n_series == 2);
  CHECK(v.series[0].nx == 4 && v.series[1].nx == 2 && v.series[1].x[0] == 2.0); /* (x0, x1) pairs */
  CHECK(text_is(v.subtitle, "observed 2, p = 0.25; reject at 30% if \xe2\x89\xa5 2; size 0.25"));
  CHECK_NEAR(v.settings->x_min, -0.58, 1e-15);
  CHECK_NEAR(v.settings->y_max, 0.6, 1e-15);

  CHECK_STATUS(datamunge_stats_test_reference_plot(&b, &r, NAN, DATAMUNGE_STATS_ALTERNATIVE_GREATER, 0.3,
                                                   datamunge_text_of("S")),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "test_reference_plot: statistic must be finite");
  CHECK_STATUS(datamunge_stats_test_reference_plot(&b, &r, 1, DATAMUNGE_STATS_ALTERNATIVE_GREATER, 1.5,
                                                   datamunge_text_of("S")),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "reference_critical_values: alpha must lie in (0, 1)");
  r.support_size = 0, r.mass_size = 0;
  CHECK_STATUS(datamunge_stats_test_reference_plot(&b, &r, 1, DATAMUNGE_STATS_ALTERNATIVE_GREATER, 0.3,
                                                   datamunge_text_of("S")),
               DATAMUNGE_INVALID_ARGUMENT);
  datamunge_plot_RPlot_free(plot);
  return check_finish();
}
