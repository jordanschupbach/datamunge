/* C tests for datamunge/stats/control_chart_rules.h. */
#include <datamunge/base/alloc.h>
#include <datamunge/plot/plot.h>
#include <datamunge/stats/control_chart_rules.h>

#include <math.h>
#include <string.h>

#include "../check.h"

static void fill(datamunge_stats_ControlChartPoint* p, const double* v, size_t n) {
  size_t i;
  for (i = 0; i < n; ++i) {
    p[i].index = i + 1;
    p[i].value = v[i];
    p[i].center = 10;
    p[i].lower = 7;
    p[i].upper = 13;
    p[i].outside = v[i] < 7 || v[i] > 13;
  }
}

static void test_rules(void) {
  datamunge_stats_ControlChartPoint p[21];
  double v[21];
  datamunge_stats_RuleViolation* out = NULL;
  size_t n = 0, i;
  /* Twelve alternating points, then nine above the centre: the header example (9 Nelson signals). */
  for (i = 0; i < 12; ++i) v[i] = 10 + (i % 2 ? 0.1 : -0.1);
  for (i = 12; i < 21; ++i) v[i] = 10.05;
  fill(p, v, 21);
  CHECK_OK(datamunge_stats_run_rule_violations(p, 21, DATAMUNGE_STATS_RULE_SET_NELSON, 3.0, &out, &n));
  CHECK(n == 9);
  for (i = 1; i < n; ++i) CHECK(out[i - 1].position < out[i].position || out[i - 1].rule < out[i].rule);
  datamunge_free(out);
  /* One point beyond the limit, Western Electric rule 1. */
  v[5] = 20;
  fill(p, v, 6);
  CHECK_OK(datamunge_stats_run_rule_violations(p, 6, DATAMUNGE_STATS_RULE_SET_WESTERN_ELECTRIC, 3.0, &out, &n));
  CHECK(n == 1 && out[0].position == 5 && out[0].rule == DATAMUNGE_STATS_RUN_RULE_BEYOND_LIMITS);
  datamunge_free(out);
  /* Eight in a row above: rule 9 at the eighth point. */
  for (i = 0; i < 8; ++i) v[i] = 10.5;
  fill(p, v, 8);
  CHECK_OK(datamunge_stats_run_rule_violations(p, 8, DATAMUNGE_STATS_RULE_SET_WESTERN_ELECTRIC, 3.0, &out, &n));
  CHECK(n == 1 && out[0].position == 7 && out[0].rule == DATAMUNGE_STATS_RUN_RULE_EIGHT_SAME_SIDE);
  datamunge_free(out);
  CHECK_OK(datamunge_stats_run_rule_violations(p, 0, DATAMUNGE_STATS_RULE_SET_NELSON, 3.0, &out, &n));
  CHECK(n == 0 && out == NULL);
  CHECK_STATUS(datamunge_stats_run_rule_violations(p, 8, DATAMUNGE_STATS_RULE_SET_NELSON, 0.0, &out, &n),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "run_rule_violations: sigma multiplier must be positive");
  p[3].lower = 11;
  CHECK_STATUS(datamunge_stats_run_rule_violations(p, 8, DATAMUNGE_STATS_RULE_SET_NELSON, 3.0, &out, &n),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "run_rule_violations: limits must bracket the centre line");
}

static void test_plot_run_rules(void) {
  datamunge_stats_ControlChartPoint p[9];
  const double v[9] = {1, 2, 1, 2, 1, 2, 1, 2, 9};
  datamunge_plot_RPlot* plot = NULL;
  datamunge_plot_PlotBuilder b;
  datamunge_plot_PlotView view;
  size_t i;
  fill(p, v, 9);
  for (i = 0; i < 9; ++i) p[i].center = 2, p[i].lower = 0, p[i].upper = 4, p[i].outside = v[i] > 4;
  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  b = datamunge_plot_RPlot_builder(plot);
  CHECK_OK(datamunge_stats_plot_run_rules(&b, datamunge_text_of("Individuals chart"), datamunge_text_of("x"), p, 9,
                                          DATAMUNGE_STATS_RULE_SET_WESTERN_ELECTRIC, 3.0));
  datamunge_plot_RPlot_view(plot, &view);
  CHECK(view.title.size == strlen("Individuals chart with run rules"));
  CHECK(memcmp(view.title.data, "Individuals chart with run rules", view.title.size) == 0);
  CHECK(view.n_series >= 10);
  datamunge_plot_RPlot_free(plot);
  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  b = datamunge_plot_RPlot_builder(plot);
  CHECK_STATUS(datamunge_stats_plot_run_rules(&b, datamunge_text_of(""), datamunge_text_of("x"), p, 0,
                                              DATAMUNGE_STATS_RULE_SET_NELSON, 3.0),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_run_rules: empty chart");
  datamunge_plot_RPlot_free(plot);
}

static void test_t2(void) {
  const double s[4] = {1, 0.85, 0.85, 1};
  const double x[2] = {1.5, -1.5}, mu[2] = {0, 0};
  double u[2], c[2];
  datamunge_stats_T2Decomposition d;
  datamunge_plot_RPlot* plot = NULL;
  datamunge_plot_PlotBuilder b;
  datamunge_plot_PlotView view;
  CHECK_OK(datamunge_stats_t2_decomposition(x, 2, mu, 2, datamunge_cmat_f64_of(s, 2, 2), 0.0027, &d, u, c));
  /* d' S^-1 d = 9 / 0.15 * (1 + 0.85) / 2 ... = 30 for this observation. */
  CHECK_NEAR(d.total, 30.0, 1e-9);
  CHECK_NEAR(u[0], 2.25, 1e-12);
  CHECK_NEAR(c[0], 27.75, 1e-9);
  CHECK_NEAR(d.critical, 9.0, 0.02);
  CHECK(d.total_critical > d.critical);
  CHECK_STATUS(datamunge_stats_t2_decomposition(x, 1, mu, 2, datamunge_cmat_f64_of(s, 2, 2), 0.0027, &d, u, c),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "t2_decomposition: sizes do not match");
  CHECK_STATUS(datamunge_stats_t2_decomposition(x, 2, mu, 2, datamunge_cmat_f64_of(s, 2, 2), 1.0, &d, u, c),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "t2_decomposition: alpha must lie in (0, 1)");
  {
    const double bad[4] = {1, 2, 2, 1};
    CHECK_STATUS(datamunge_stats_t2_decomposition(x, 2, mu, 2, datamunge_cmat_f64_of(bad, 2, 2), 0.01, &d, u, c),
                 DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "t2_decomposition: covariance must be positive definite");
  }
  CHECK_OK(datamunge_stats_t2_decomposition(x, 2, mu, 2, datamunge_cmat_f64_of(s, 2, 2), 0.0027, &d, u, c));
  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  b = datamunge_plot_RPlot_builder(plot);
  CHECK_OK(datamunge_stats_plot_t2_decomposition(&b, &d, u, 2, c, 2, NULL, 0, datamunge_text_of("")));
  datamunge_plot_RPlot_view(plot, &view);
  CHECK(view.n_series == 8);
  CHECK(view.n_x_tick_labels == 2 && view.x_tick_labels[1].size == 2 && memcmp(view.x_tick_labels[1].data, "X2", 2) == 0);
  CHECK(view.subtitle.size > 0 && memcmp(view.subtitle.data, "T\xc2\xb2 30.0", 7) == 0);
  CHECK_STATUS(datamunge_stats_plot_t2_decomposition(&b, &d, u, 2, c, 1, NULL, 0, datamunge_text_of("")),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_t2_decomposition: empty decomposition");
  {
    const datamunge_text one = datamunge_text_of("a");
    CHECK_STATUS(datamunge_stats_plot_t2_decomposition(&b, &d, u, 2, c, 2, &one, 1, datamunge_text_of("")),
                 DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "plot_t2_decomposition: one name per variable");
  }
  datamunge_plot_RPlot_free(plot);
}

int main(void) {
  test_rules();
  test_plot_run_rules();
  test_t2();
  return check_finish();
}
