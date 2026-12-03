/* C tests for datamunge/stats/tukey_hsd.h. */
#include <datamunge/random/distributions.h>
#include <datamunge/stats/tukey_hsd.h>

#include <math.h>
#include <string.h>

#include "../check.h"

static void test_distribution(void) {
  double lo = 0, up = 0, t = 0, q = 0, back = 0;
  /* Two means: the range is |difference| and P(Q > q) = 2 P(T < -q / sqrt 2). */
  CHECK_OK(datamunge_stats_studentized_range_cdf(3.0, 2, 10, 0, &up));
  CHECK_OK(datamunge_random_student_t_cdf(-3.0 / sqrt(2.0), 10, &t));
  CHECK_NEAR(up, 2 * t, 1e-15);
  CHECK_OK(datamunge_stats_studentized_range_cdf(3.5, 4, 12, 1, &lo));
  CHECK_OK(datamunge_stats_studentized_range_cdf(3.5, 4, 12, 0, &up));
  CHECK_NEAR(lo + up, 1.0, 1e-12);
  CHECK(lo > 0.8 && lo < 0.95);
  CHECK_OK(datamunge_stats_studentized_range_cdf(-1, 4, 12, 1, &lo));
  CHECK(lo == 0);
  CHECK_OK(datamunge_stats_studentized_range_cdf(INFINITY, 4, 12, 1, &lo));
  CHECK(lo == 1);
  CHECK_OK(datamunge_stats_studentized_range_cdf(2.0, 3, 1.5, 1, &lo)); /* log-u branch */
  CHECK(lo > 0 && lo < 1);
  CHECK_OK(datamunge_stats_studentized_range_cdf(2.0, 3, 1e5, 1, &lo)); /* infinite-df branch */
  CHECK(lo > 0 && lo < 1);
  /* qtukey(0.95, 3, 10) = 3.877 (R). */
  CHECK_OK(datamunge_stats_studentized_range_quantile(0.95, 3, 10, &q));
  CHECK_NEAR(q, 3.877, 1e-3);
  CHECK_OK(datamunge_stats_studentized_range_cdf(q, 3, 10, 1, &back));
  CHECK_NEAR(back, 0.95, 1e-8);

  CHECK_STATUS(datamunge_stats_studentized_range_cdf(1, 1, 10, 1, &lo), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "studentized range: nmeans must be at least 2");
  CHECK_STATUS(datamunge_stats_studentized_range_cdf(1, 3, 0.5, 1, &lo), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "studentized range: df must be at least 1");
  CHECK_STATUS(datamunge_stats_studentized_range_cdf(NAN, 3, 5, 1, &lo), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "studentized range: q is NaN");
  CHECK_STATUS(datamunge_stats_studentized_range_quantile(1, 3, 5, &q), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "studentized range: p must be in (0, 1)");
}

static void test_fit(void) {
  const double a[] = {1, 2, 3}, b[] = {4, 5, 6}, c[] = {7, 9};
  datamunge_cvec_f64 groups[3];
  datamunge_stats_TukeyComparison out[3];
  double df = 0, mse = 0, q = 0;
  groups[0] = datamunge_cvec_f64_of(a, 3);
  groups[1] = datamunge_cvec_f64_of(b, 3);
  groups[2] = datamunge_cvec_f64_of(c, 2);
  CHECK_OK(datamunge_stats_tukey_hsd_fit(groups, 2, 0.95, out, &df, &mse));
  CHECK(df == 4);
  CHECK_NEAR(mse, 1.0, 1e-15);
  CHECK(out[0].group1 == 1 && out[0].group2 == 0);
  CHECK_NEAR(out[0].diff, 3.0, 1e-15);
  CHECK_OK(datamunge_stats_studentized_range_quantile(0.95, 2, 4, &q));
  CHECK_NEAR(out[0].upper - out[0].diff, q * sqrt(1.0 / 3.0), 1e-12);
  CHECK(out[0].p_adjusted > 0 && out[0].p_adjusted < 0.05);

  CHECK_OK(datamunge_stats_tukey_hsd_fit(groups, 3, 0.9, out, &df, &mse));
  CHECK(df == 5);
  CHECK(out[1].group1 == 2 && out[1].group2 == 0 && out[2].group1 == 2 && out[2].group2 == 1);
  CHECK_NEAR(out[1].diff, 6.0, 1e-15);

  CHECK_STATUS(datamunge_stats_tukey_hsd_fit(groups, 1, 0.95, out, &df, &mse), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "TukeyHSD: need at least two groups");
  CHECK_STATUS(datamunge_stats_tukey_hsd_fit(groups, 2, 1.5, out, &df, &mse), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "hypothesis test: require 0 < conf_level < 1");
  groups[0] = datamunge_cvec_f64_of(a, 1);
  groups[1] = datamunge_cvec_f64_of(b, 1);
  CHECK_STATUS(datamunge_stats_tukey_hsd_fit(groups, 2, 0.95, out, &df, &mse), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "TukeyHSD: need at least two residual degrees of freedom");
}

static void test_plot(void) {
  datamunge_plot_RPlot* plot = NULL;
  datamunge_plot_PlotBuilder b;
  datamunge_plot_PlotView view;
  datamunge_stats_TukeyComparisonView c[2];
  const datamunge_plot_RGB red = {220, 38, 38, 1.0}, grey = {100, 116, 139, 1.0};
  c[0].group1.data = "b";
  c[0].group1.size = 1;
  c[0].group2.data = "a";
  c[0].group2.size = 1;
  c[0].diff = 3;
  c[0].lower = 1;
  c[0].upper = 5;
  c[0].p_adjusted = 0.01;
  c[1] = c[0];
  c[1].group1.data = "ccc";
  c[1].group1.size = 3;
  c[1].p_adjusted = 0.5;
  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  b = datamunge_plot_RPlot_builder(plot);
  CHECK_OK(datamunge_stats_tukey_hsd_plot(&b, c, 2, 0.95, red, grey));
  datamunge_plot_RPlot_view(plot, &view);
  CHECK(view.n_series == 9);
  CHECK(view.series[1].color.r == 220 && view.series[5].color.r == 100);
  CHECK(view.n_y_tick_labels == 2);
  CHECK(view.y_tick_labels[0].size == 5 && memcmp(view.y_tick_labels[0].data, "ccc-a", 5) == 0);
  CHECK(view.n_legend == 2);
  CHECK(view.title.size == strlen("95% family-wise confidence level") &&
        memcmp(view.title.data, "95% family-wise confidence level", view.title.size) == 0);
  CHECK(view.settings->has_y_limits && view.settings->y_max == 1.6);
  datamunge_plot_RPlot_free(plot);
}

int main(void) {
  test_distribution();
  test_fit();
  test_plot();
  return check_finish();
}
