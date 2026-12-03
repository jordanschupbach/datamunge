/* C tests for datamunge/stats/group_comparison_plots.h. */
#include <datamunge/base/alloc.h>
#include <datamunge/plot/plot.h>
#include <datamunge/stats/group_comparison_plots.h>

#include <math.h>
#include <string.h>

#include "../check.h"

static int text_is(datamunge_text t, const char* s) { return t.size == strlen(s) && memcmp(t.data, s, t.size) == 0; }

static const double g0[5] = {1, 2, 3, 4, 5}, g1[5] = {11, 12, 13, 14, 15}, g2[5] = {2, 3, 4, 5, 6.5};
static const double* const groups[3] = {g0, g1, g2};
static const size_t sizes[3] = {5, 5, 5};

static void test_pairwise(void) {
  datamunge_stats_GroupPairTest* r = NULL;
  size_t n = 0;
  CHECK_OK(datamunge_stats_pairwise_group_tests(groups, sizes, 3, DATAMUNGE_STATS_PAIRWISE_WELCH,
                                                DATAMUNGE_STATS_P_ADJUST_BONFERRONI, &r, &n));
  CHECK(n == 3 && r[0].first == 0 && r[0].second == 1 && r[2].first == 1 && r[2].second == 2);
  CHECK(r[0].estimate == 10 && r[0].p_value < 1e-4);
  CHECK(fabs(r[1].p_adjusted - fmin(1.0, 3 * r[1].p_value)) < 1e-15);
  datamunge_free(r);
  CHECK_OK(datamunge_stats_pairwise_group_tests(groups, sizes, 2, DATAMUNGE_STATS_PAIRWISE_RANK_SUM,
                                                DATAMUNGE_STATS_P_ADJUST_NONE, &r, &n));
  CHECK(n == 1 && r[0].estimate == 10 && r[0].p_adjusted == r[0].p_value);
  datamunge_free(r);
  CHECK_STATUS(datamunge_stats_pairwise_group_tests(groups, sizes, 1, DATAMUNGE_STATS_PAIRWISE_WELCH,
                                                    DATAMUNGE_STATS_P_ADJUST_HOLM, &r, &n),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "pairwise_group_tests: need at least two groups");
  CHECK(r == NULL && n == 0);
}

static void test_plot(void) {
  const datamunge_text names[3] = {{"a", 1}, {"b", 1}, {"c", 1}};
  datamunge_plot_RPlot* p = NULL;
  datamunge_plot_PlotBuilder b;
  datamunge_plot_PlotView v;
  int style;
  for (style = 0; style < 2; ++style) {
    CHECK_OK(datamunge_plot_RPlot_create(&p));
    b = datamunge_plot_RPlot_builder(p);
    CHECK_OK(datamunge_stats_plot_group_comparison(&b, groups, sizes, 3, style ? NULL : names, style ? 0 : 3,
                                                   DATAMUNGE_STATS_PAIRWISE_WELCH, DATAMUNGE_STATS_P_ADJUST_HOLM,
                                                   (datamunge_stats_GroupPlotStyle)style, 0.05, 0, 7));
    datamunge_plot_RPlot_view(p, &v);
    CHECK(text_is(v.title, "Group comparison") && text_is(v.subtitle, "Welch t-tests, Holm-adjusted p-values"));
    CHECK(v.n_x_tick_labels == 3 && text_is(v.x_tick_labels[2], style ? "3" : "c"));
    CHECK(v.n_series > 3);
    CHECK(v.settings->x_min == 0.4 && v.settings->x_max == 3.6);
    datamunge_plot_RPlot_free(p);
  }
  CHECK_OK(datamunge_plot_RPlot_create(&p));
  b = datamunge_plot_RPlot_builder(p);
  CHECK_STATUS(datamunge_stats_plot_group_comparison(&b, groups, sizes, 3, names, 2, DATAMUNGE_STATS_PAIRWISE_WELCH,
                                                     DATAMUNGE_STATS_P_ADJUST_HOLM, DATAMUNGE_STATS_GROUP_PLOT_BOX, 0.05,
                                                     0, 1),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_group_comparison: one name per group");
  CHECK_STATUS(datamunge_stats_plot_group_comparison(&b, groups, sizes, 3, NULL, 0, DATAMUNGE_STATS_PAIRWISE_WELCH,
                                                     DATAMUNGE_STATS_P_ADJUST_HOLM, DATAMUNGE_STATS_GROUP_PLOT_BOX, 1.0,
                                                     0, 1),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_group_comparison: alpha must lie in (0, 1)");
  datamunge_plot_RPlot_free(p);
}

int main(void) {
  test_pairwise();
  test_plot();
  return check_finish();
}
