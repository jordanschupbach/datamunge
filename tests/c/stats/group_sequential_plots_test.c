/* C tests for stats/group_sequential_plots.h. */
#include <datamunge/stats/group_sequential_plots.h>

#include <math.h>
#include <string.h>

#include "../check.h"

static int text_is(datamunge_text t, const char* s) { return t.size == strlen(s) && memcmp(t.data, s, t.size) == 0; }

int main(void) {
  const double t[3] = {1.0 / 3, 2.0 / 3, 1}, eff[3] = {3.7, 2.5, 2.0}, fut[3] = {-0.5, 0.8, 2.0},
               ca[3] = {0.0001, 0.006, 0.025};
  const datamunge_stats_AlphaSpending as = {DATAMUNGE_STATS_SPENDING_OBRIEN_FLEMING, 0.025, 1},
                                      bs = {DATAMUNGE_STATS_SPENDING_POWER, 0.1, 2};
  const double z1[2] = {1.0, 2.6}, z2[2] = {1.0, 0.5}, z3[1] = {1.0}, zn[1] = {NAN};
  datamunge_plot_RPlot *rb = NULL, *rs = NULL;
  datamunge_plot_PlotBuilder bb, sb;
  datamunge_plot_PlotView vb, vs;
  CHECK_OK(datamunge_plot_RPlot_create(&rb));
  CHECK_OK(datamunge_plot_RPlot_create(&rs));
  bb = datamunge_plot_RPlot_builder(rb);
  sb = datamunge_plot_RPlot_builder(rs);
  CHECK_OK(datamunge_stats_plot_group_sequential(&bb, &sb, t, 3, eff, 3, fut, 3, ca, 3, &as, &bs, 1.07, z1, 2));
  datamunge_plot_RPlot_view(rb, &vb);
  datamunge_plot_RPlot_view(rs, &vs);
  CHECK(text_is(vb.title, "Group-sequential boundaries"));
  CHECK(text_is(vb.subtitle, "look 2: Z = 2.6 \xe2\x89\xa5 2.5, stop for efficacy"));
  /* 2 regions, efficacy line + points, futility line + points, observed line + points */
  CHECK(vb.n_series == 8 && vb.series[6].nx == 2);
  /* lo = min(-0.5, 0) - 0.6 = -1.1; hi = 3.7 + 0.6 = 4.3 */
  CHECK(vb.series[0].nx == 5 && vb.series[0].y[0] == 3.7 + 0.6 && vb.series[1].y[4] == -1.1);
  CHECK(vb.settings->x_max == 1.02);
  CHECK(text_is(vs.title, "Error spending"));
  CHECK(text_is(vs.subtitle, "maximum information 1.070 \xc3\x97 fixed design"));
  CHECK(text_is(vs.series[0].label, "\xce\xb1 spent (total 0.025)"));
  CHECK(text_is(vs.series[1].label, "\xce\xb2 spent (total 0.1)"));
  CHECK(vs.series[0].nx == 101);
  CHECK_NEAR(vs.series[0].y[100], 1, 1e-12);
  CHECK_NEAR(vs.series[1].y[50], 0.25, 1e-12);
  CHECK_NEAR(vs.series[2].y[2], 1, 1e-15);
  CHECK_NEAR(vs.series[3].y[1], 4.0 / 9, 1e-12);
  datamunge_plot_RPlot_free(rb);
  datamunge_plot_RPlot_free(rs);

  CHECK_OK(datamunge_plot_RPlot_create(&rb));
  CHECK_OK(datamunge_plot_RPlot_create(&rs));
  bb = datamunge_plot_RPlot_builder(rb);
  sb = datamunge_plot_RPlot_builder(rs);
  CHECK_OK(datamunge_stats_plot_group_sequential(&bb, &sb, t, 3, eff, 3, fut, 3, ca, 3, &as, &bs, 1.07, z2, 2));
  datamunge_plot_RPlot_view(rb, &vb);
  CHECK(text_is(vb.subtitle, "look 2: Z = 0.5 < 0.8, futility (non-binding)"));
  CHECK_OK(datamunge_stats_plot_group_sequential(&bb, &sb, t, 3, eff, 3, fut, 3, ca, 3, &as, &bs, 1.07, z3, 1));
  datamunge_plot_RPlot_view(rb, &vb);
  CHECK(text_is(vb.subtitle, "look 1: Z = 1 between boundaries, continue"));
  CHECK_OK(datamunge_stats_plot_group_sequential(&bb, &sb, t, 3, eff, 3, fut, 3, ca, 3, &as, &bs, 1.07, NULL, 0));
  datamunge_plot_RPlot_view(rb, &vb);
  CHECK(text_is(vb.subtitle, "no data yet"));
  CHECK_STATUS(datamunge_stats_plot_group_sequential(&bb, &sb, t, 1, eff, 1, fut, 1, ca, 1, &as, &bs, 1, z1, 2),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_group_sequential: more statistics than looks");
  CHECK_STATUS(datamunge_stats_plot_group_sequential(&bb, &sb, t, 3, eff, 3, fut, 3, ca, 3, &as, &bs, 1, zn, 1),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_group_sequential: NaN statistic");
  CHECK_STATUS(datamunge_stats_plot_group_sequential(&bb, &sb, t, 3, eff, 2, fut, 3, ca, 3, &as, &bs, 1, NULL, 0),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_group_sequential: design arrays shorter than the fractions");
  CHECK_STATUS(datamunge_stats_plot_group_sequential(&bb, &sb, t, 0, eff, 0, fut, 0, ca, 0, &as, &bs, 1, NULL, 0),
               DATAMUNGE_INVALID_ARGUMENT);
  datamunge_plot_RPlot_free(rb);
  datamunge_plot_RPlot_free(rs);
  return check_finish();
}
