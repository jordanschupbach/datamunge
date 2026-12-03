/* C tests for stats/membership_plots.h. */
#include <datamunge/stats/membership_plots.h>

#include <datamunge/plot/palette.h>

#include <math.h>
#include <string.h>

#include "../check.h"

static int text_is(datamunge_text t, const char* s) { return t.size == strlen(s) && memcmp(t.data, s, t.size) == 0; }

int main(void) {
  const datamunge_plot_RGB* pal = NULL;
  const double pure[2] = {1, 0}, half[2] = {0.5, 0.5}, bad[2] = {0.5, 0.6}, neg[2] = {-0.1, 1.1};
  const double m[4][2] = {{0.2, 0.8}, {0.9, 0.1}, {0.55, 0.45}, {0.1, 0.9}};
  const double x[4] = {0, 1, 2, 3}, y[4] = {1, 2, 3, 5}, cx[1] = {1}, cy[1] = {1};
  datamunge_cvec_f64 rows[4];
  datamunge_plot_RGB c;
  datamunge_plot_RPlot* rp = NULL;
  datamunge_plot_PlotBuilder b;
  datamunge_plot_PlotView v;
  size_t i;
  datamunge_plot_class_palette(&pal);
  CHECK_OK(datamunge_stats_membership_color(pure, 2, &c));
  CHECK(c.r == pal[0].r && c.g == pal[0].g && c.b == pal[0].b && c.alpha == 1.0);
  CHECK_OK(datamunge_stats_membership_color(half, 2, &c));
  CHECK(c.r == (int)lround(0.5 * pal[0].r + 0.5 * pal[1].r));
  CHECK_STATUS(datamunge_stats_membership_color(bad, 2, &c), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "membership: each row must sum to one");
  CHECK_STATUS(datamunge_stats_membership_color(neg, 2, &c), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "membership: values must be nonnegative");
  CHECK_STATUS(datamunge_stats_membership_color(pure, 0, &c), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "membership: empty row");

  for (i = 0; i < 4; ++i) rows[i] = datamunge_cvec_f64_of(m[i], 2);
  CHECK_OK(datamunge_plot_RPlot_create(&rp));
  b = datamunge_plot_RPlot_builder(rp);
  CHECK_OK(datamunge_stats_plot_membership_points(&b, x, 4, y, 4, rows, 4, cx, 1, cy, 1, 0.6, datamunge_text_of("a"),
                                                  datamunge_text_of("b")));
  datamunge_plot_RPlot_view(rp, &v);
  CHECK(text_is(v.subtitle, "4 points; 1 with largest membership below 0.6"));
  /* ring layer, four points, centres */
  CHECK(v.n_series == 6 && v.series[0].nx == 1 && v.series[0].x[0] == 2);
  CHECK(v.n_legend == 4 && text_is(v.legend_labels[0], "cluster 1") && text_is(v.legend_labels[3], "largest membership < 0.6"));
  CHECK_NEAR(v.settings->y_max, 5 + (0.12 + 0.28) * 4, 1e-12);
  datamunge_plot_RPlot_free(rp);

  CHECK_OK(datamunge_plot_RPlot_create(&rp));
  b = datamunge_plot_RPlot_builder(rp);
  CHECK_OK(datamunge_stats_plot_membership_bars(&b, rows, 4));
  datamunge_plot_RPlot_view(rp, &v);
  CHECK(text_is(v.title, "Membership by observation"));
  CHECK(text_is(v.subtitle, "mean largest membership by cluster: 0.725, 0.85"));
  CHECK(v.settings->x_min == -0.5 && v.settings->x_max == 3.5);
  CHECK_STATUS(datamunge_stats_plot_membership_bars(&b, rows, 0), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_membership_bars: no rows");
  rows[1] = datamunge_cvec_f64_of(m[1], 1);
  CHECK_STATUS(datamunge_stats_plot_membership_bars(&b, rows, 4), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_membership_bars: rows must have equal length");
  CHECK_STATUS(datamunge_stats_plot_membership_points(&b, x, 3, y, 4, rows, 4, NULL, 0, NULL, 0, 0.6,
                                                      datamunge_text_of("a"), datamunge_text_of("b")),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_membership_points: x, y and membership must match");
  CHECK_STATUS(datamunge_stats_plot_membership_points(&b, x, 4, y, 4, rows, 4, cx, 1, NULL, 0, 0.6,
                                                      datamunge_text_of("a"), datamunge_text_of("b")),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_membership_points: centre coordinates must match");
  datamunge_plot_RPlot_free(rp);
  return check_finish();
}
