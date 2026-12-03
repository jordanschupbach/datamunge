/* C tests for stats/control_chart.h. */
#include "../check.h"

#include <datamunge/stats/control_chart.h>

#include <math.h>
#include <string.h>

static datamunge_stats_ControlChartOptions opts(double k, size_t baseline) {
  datamunge_stats_ControlChartOptions o;
  o.sigma_multiplier = k;
  o.baseline_size = baseline;
  return o;
}

static void test_attribute(void) {
  datamunge_stats_ControlChart c;
  const size_t counts[] = {2, 3, 4, 16};
  const size_t def[] = {1, 2};
  const size_t sizes[] = {10, 20};
  CHECK_OK(datamunge_stats_c_chart(counts, 4, opts(3, 3), &c));
  CHECK_STR(c.title, "c-chart");
  CHECK_STR(c.statistic, "Defect count");
  CHECK(c.n_points == 4);
  CHECK_NEAR(c.points[0].center, 3.0, 1e-15);
  CHECK_NEAR(c.points[0].upper, 3.0 + 3.0 * sqrt(3.0), 1e-12);
  CHECK(c.points[0].lower == 0.0);
  CHECK(c.points[3].outside && !c.points[0].outside);
  CHECK(c.points[3].index == 4);
  datamunge_stats_ControlChart_clear(&c);
  CHECK(c.points == NULL && c.n_points == 0);
  /* p-chart: pooled 3/30; limits clipped to [0, 1]. */
  CHECK_OK(datamunge_stats_p_chart(def, 2, sizes, 2, opts(3, 0), &c));
  CHECK_NEAR(c.points[0].center, 0.1, 1e-15);
  CHECK(c.points[0].lower == 0.0);
  CHECK_NEAR(c.points[1].upper, 0.1 + 3 * sqrt(0.09 / 20), 1e-12);
  datamunge_stats_ControlChart_clear(&c);
  CHECK_STATUS(datamunge_stats_c_chart(counts, 0, opts(3, 0), &c), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "control chart: invalid baseline size or limit multiplier");
  CHECK_STATUS(datamunge_stats_p_chart(def, 2, sizes, 1, opts(3, 0), &c), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "control chart: counts and denominators differ in length");
  {
    const size_t zero[] = {0, 0};
    CHECK_STATUS(datamunge_stats_laney_p_chart(zero, 2, sizes, 2, opts(3, 0), &c), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "Laney chart: baseline theoretical variance is zero");
  }
  CHECK_OK(datamunge_stats_laney_u_chart(counts, 2, (const double[]){1.0, 2.0}, 2, opts(3, 0), &c));
  CHECK(strstr(c.title, "Laney u") == c.title);
  datamunge_stats_ControlChart_clear(&c);
}

static void test_continuous(void) {
  datamunge_stats_ControlChart c, d;
  const double v[] = {1, 2, 3};
  const double huge[] = {1e308, -1e308, 1e308};
  CHECK_OK(datamunge_stats_individuals_chart(v, 3, opts(3, 0), &c));
  CHECK_NEAR(c.points[0].center, 2.0, 1e-15);
  /* mean moving range 1 / d2(2) */
  CHECK_NEAR(c.points[0].upper - c.points[0].center, 3.0 / 1.12837916709551257, 1e-12);
  datamunge_stats_ControlChart_clear(&c);
  CHECK_OK(datamunge_stats_moving_range_chart(v, 3, opts(3, 0), &c));
  CHECK(c.n_points == 2 && c.points[0].index == 2 && c.points[0].value == 1.0);
  datamunge_stats_ControlChart_clear(&c);
  CHECK_STATUS(datamunge_stats_individuals_chart(v, 1, opts(3, 0), &c), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_stats_moving_range_chart(huge, 3, opts(1e308, 0), &c), DATAMUNGE_OVERFLOW);
  CHECK_STR(datamunge_last_error(), "control chart: statistic or limit is not finite");
  CHECK(c.points == NULL);
  CHECK_OK(datamunge_stats_ewma_chart(v, 3, 0, 1, 1.0, 3, &c));
  CHECK(c.points[2].value == 3.0 && c.points[2].upper == 3.0);
  datamunge_stats_ControlChart_clear(&c);
  CHECK_STATUS(datamunge_stats_ewma_chart(v, 3, 0, 1, 0.0, 3, &c), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "EWMA chart: lambda must be in (0, 1]");
  CHECK_OK(datamunge_stats_moving_average_chart(v, 3, 2, 0, 1, 3, &c));
  CHECK(c.n_points == 2 && c.points[0].value == 1.5 && c.points[1].index == 3);
  datamunge_stats_ControlChart_clear(&c);
  CHECK_OK(datamunge_stats_moving_sd_chart(v, 3, 2, 1, 3, &c));
  CHECK_NEAR(c.points[0].value, sqrt(0.5), 1e-15);
  CHECK_NEAR(c.points[0].center, sqrt(2.0 / 3.14159265358979323846), 1e-15);
  datamunge_stats_ControlChart_clear(&c);
  CHECK_STATUS(datamunge_stats_moving_sd_chart(v, 3, 1, 1, 3, &c), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "moving SD chart: invalid window");
  CHECK_OK(datamunge_stats_cusum_chart(v, 3, 0, 1, 0.5, 5, &c, &d));
  CHECK(c.points[2].value == 4.5 && d.points[2].value == 0.0 && c.points[2].upper == 5.0);
  CHECK_STR(d.title, "Downward CUSUM");
  datamunge_stats_ControlChart_clear(&c);
  datamunge_stats_ControlChart_clear(&d);
  CHECK_STATUS(datamunge_stats_cusum_chart(v, 3, 0, 1, -1, 5, &c, &d), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "CUSUM chart: invalid reference");
}

static void test_subgroups(void) {
  const double a[] = {2, 3}, b[] = {3, 4};
  datamunge_cvec_f64 g[2];
  datamunge_stats_ControlChart c;
  g[0] = datamunge_cvec_f64_of(a, 2);
  g[1] = datamunge_cvec_f64_of(b, 2);
  CHECK_OK(datamunge_stats_xbar_chart(g, 2, opts(3, 0), &c));
  CHECK_NEAR(c.points[0].center, 3.0, 1e-15);
  CHECK(c.points[0].value == 2.5);
  datamunge_stats_ControlChart_clear(&c);
  CHECK_OK(datamunge_stats_r_chart(g, 2, opts(3, 0), &c));
  CHECK_NEAR(c.points[0].center, 1.0, 1e-15);
  CHECK(c.points[0].lower == 0.0);
  datamunge_stats_ControlChart_clear(&c);
  CHECK_OK(datamunge_stats_s_chart(g, 2, opts(3, 0), &c));
  CHECK_NEAR(c.points[1].value, sqrt(0.5), 1e-15);
  datamunge_stats_ControlChart_clear(&c);
  g[1] = datamunge_cvec_f64_of(b, 1);
  CHECK_STATUS(datamunge_stats_xbar_s_chart(g, 2, opts(3, 0), &c), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "control chart: unsupported subgroup size");
}

static void test_events(void) {
  const size_t gaps[] = {5, 8, 4, 11};
  const double t[] = {0.5, 1, 0.75, 2};
  datamunge_stats_ControlChart c;
  CHECK_OK(datamunge_stats_g_chart(gaps, 4, opts(3, 0), &c));
  CHECK(c.n_points == 4 && c.points[0].lower == 0.0 && c.points[0].center >= 0);
  datamunge_stats_ControlChart_clear(&c);
  CHECK_OK(datamunge_stats_t_chart(t, 4, opts(3, 0), &c));
  CHECK_NEAR(c.points[0].center, 1.0625 * log(2.0), 1e-12);
  datamunge_stats_ControlChart_clear(&c);
  CHECK_STATUS(datamunge_stats_t_chart(t, 4, opts(200, 0), &c), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "control chart: tail probability underflows");
}

static void test_hotelling(void) {
  const double cov[] = {1, 0, 0, 1}, target[] = {0, 0}, x[] = {1, 2}, asym[] = {1, 0.5, 0, 1};
  datamunge_cvec_f64 obs[1];
  datamunge_stats_ControlChart c;
  obs[0] = datamunge_cvec_f64_of(x, 2);
  CHECK_OK(datamunge_stats_hotelling_t2_chart(obs, 1, target, 2, datamunge_cmat_f64_of(cov, 2, 2), 0.0027, &c));
  CHECK_NEAR(c.points[0].value, 5.0, 1e-15);
  CHECK(c.points[0].center == 2.0 && c.points[0].lower == 0.0);
  CHECK_NEAR(c.points[0].upper, -2 * log(0.0027), 1e-9);
  datamunge_stats_ControlChart_clear(&c);
  CHECK_STATUS(datamunge_stats_hotelling_t2_chart(obs, 1, target, 2, datamunge_cmat_f64_of(asym, 2, 2), 0.0027, &c),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Hotelling chart: covariance must be finite and symmetric");
  CHECK_STATUS(datamunge_stats_hotelling_t2_chart(obs, 1, target, 2, datamunge_cmat_f64_of(cov, 2, 2), 1.0, &c),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Hotelling chart: invalid data, covariance shape or alpha");
}

static void test_plot(void) {
  const size_t counts[] = {2, 3, 4, 16};
  datamunge_stats_ControlChart c;
  datamunge_plot_RPlot* plot = NULL;
  datamunge_plot_PlotBuilder pb;
  datamunge_plot_PlotView v;
  CHECK_OK(datamunge_stats_c_chart(counts, 4, opts(3, 3), &c));
  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  pb = datamunge_plot_RPlot_builder(plot);
  CHECK_OK(datamunge_stats_ControlChart_plot(&pb, datamunge_text_of(c.title), datamunge_text_of(c.statistic), c.points,
                                             c.n_points));
  datamunge_plot_RPlot_view(plot, &v);
  /* center, lower, upper, statistic line, statistic points, flagged points */
  CHECK(v.n_series == 6);
  CHECK(v.series[5].kind == DATAMUNGE_PLOT_KIND_SCATTER && v.series[5].nx == 1);
  CHECK(v.settings->has_y_limits);
  CHECK(v.title.size == 7 && memcmp(v.title.data, "c-chart", 7) == 0);
  datamunge_plot_RPlot_free(plot);
  datamunge_stats_ControlChart_clear(&c);
}

int main(void) {
  test_attribute();
  test_continuous();
  test_subgroups();
  test_events();
  test_hotelling();
  test_plot();
  return check_finish();
}
