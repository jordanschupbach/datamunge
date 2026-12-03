/* C tests for stats/survival.h. */
#include "../check.h"

#include <datamunge/stats/survival.h>

#include <math.h>
#include <string.h>

static datamunge_stats_SurvivalObservation ob(double t, int e) {
  datamunge_stats_SurvivalObservation o;
  o.time = t;
  o.event = e != 0;
  return o;
}

static void test_kaplan_meier(void) {
  datamunge_stats_SurvivalObservation d[4];
  datamunge_stats_KaplanMeierEstimate e;
  d[0] = ob(3, 1), d[1] = ob(1, 1), d[2] = ob(2, 0), d[3] = ob(3, 0);
  CHECK_OK(datamunge_stats_kaplan_meier(d, 4, &e));
  CHECK(e.n_points == 3);
  CHECK(e.points[0].time == 1 && e.points[0].at_risk == 4 && e.points[0].events == 1);
  CHECK_NEAR(e.points[0].survival, 0.75, 1e-15);
  CHECK_NEAR(e.points[0].standard_error, 0.75 * sqrt(1.0 / 12.0), 1e-15);
  CHECK(e.points[1].censored == 1 && e.points[1].events == 0);
  /* At t = 3: 2 at risk, 1 event, 1 censored: S = 0.75 * 0.5. */
  CHECK_NEAR(e.points[2].survival, 0.375, 1e-15);
  CHECK(e.points[2].censored == 1);
  CHECK(e.has_median && e.median_time == 3);
  datamunge_stats_KaplanMeierEstimate_clear(&e);
  CHECK(e.points == NULL);
  CHECK_STATUS(datamunge_stats_kaplan_meier(d, 0, &e), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "survival: no observations");
  d[1].time = -1;
  CHECK_STATUS(datamunge_stats_kaplan_meier(d, 4, &e), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "survival: times must be finite and nonnegative");
}

static void test_prentice_wilcoxon(void) {
  datamunge_stats_SurvivalObservation x[3], y[3];
  double s[2];
  datamunge_stats_HypothesisTestResult r;
  x[0] = ob(1, 1), x[1] = ob(2, 1), x[2] = ob(3, 1);
  y[0] = ob(4, 1), y[1] = ob(5, 0), y[2] = ob(6, 1);
  /* Two events at distinct times: weights 2/3 then 1/3 * ... */
  CHECK_OK(datamunge_stats_prentice_wilcoxon_scores(x, 2, s));
  CHECK_NEAR(s[0], 2.0 / 3.0 * 0.5 - 2.0 / 3.0, 1e-15);
  CHECK_OK(datamunge_stats_prentice_wilcoxon_test(x, 3, y, 3, DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED, &r));
  CHECK(r.parameter1 == 3 && r.parameter2 == 3);
  CHECK(r.p_value > 0 && r.p_value < 1);
  CHECK_STR(r.method, "Prentice-Wilcoxon survival test (normal approximation)");
  datamunge_stats_HypothesisTestResult_clear(&r);
  CHECK_STATUS(datamunge_stats_prentice_wilcoxon_test(x, 3, y, 0, DATAMUNGE_STATS_ALTERNATIVE_LESS, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Prentice-Wilcoxon: both groups are required");
  CHECK_STATUS(datamunge_stats_prentice_wilcoxon_test(x, 3, y, 3, (datamunge_stats_Alternative)9, &r),
               DATAMUNGE_INVALID_ARGUMENT);
}

static void test_cox(void) {
  datamunge_stats_SurvivalObservation d[6];
  const double c[6] = {1, 0, 1, 0, 1, 0};
  datamunge_cvec_f64 rows[6];
  datamunge_stats_CoxPHFit fit;
  double s, prof = 1;
  size_t i;
  d[0] = ob(1, 1), d[1] = ob(2, 1), d[2] = ob(3, 0), d[3] = ob(4, 1), d[4] = ob(5, 1), d[5] = ob(6, 1);
  for (i = 0; i < 6; ++i) rows[i] = datamunge_cvec_f64_of(&c[i], 1);
  CHECK_OK(datamunge_stats_cox_ph(d, 6, rows, 6, DATAMUNGE_STATS_COX_TIES_EFRON, &fit));
  CHECK(fit.p == 1 && fit.n_event_times == 5);
  CHECK(fit.reference[0] == 0.5);
  CHECK(fit.log_likelihood >= fit.null_log_likelihood);
  CHECK(isfinite(fit.coefficients[0]) && fit.standard_errors[0] > 0);
  for (i = 1; i < fit.n_event_times; ++i)
    CHECK(fit.log_baseline_cumulative_hazard[i] > fit.log_baseline_cumulative_hazard[i - 1]);
  CHECK_OK(datamunge_stats_CoxPHFit_predict_survival(&fit, 0.5, &prof, 1, &s));
  CHECK(s == 1.0);
  CHECK_OK(datamunge_stats_CoxPHFit_predict_survival(&fit, 6, &prof, 1, &s));
  CHECK_NEAR(s, exp(-exp(fit.log_baseline_cumulative_hazard[4] + fit.coefficients[0] * 0.5)), 1e-12);
  CHECK_STATUS(datamunge_stats_CoxPHFit_predict_survival(&fit, -1, &prof, 1, &s), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "cox_ph: supply a finite nonnegative time and one finite value per covariate");
  datamunge_stats_CoxPHFit_clear(&fit);
  CHECK(fit.coefficients == NULL);
  CHECK_STATUS(datamunge_stats_cox_ph(d, 6, rows, 5, DATAMUNGE_STATS_COX_TIES_EFRON, &fit), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "cox_ph: supply one covariate row per observation and a valid tie method");
  {
    const double k[6] = {2, 2, 2, 2, 2, 2};
    for (i = 0; i < 6; ++i) rows[i] = datamunge_cvec_f64_of(&k[i], 1);
    CHECK_STATUS(datamunge_stats_cox_ph(d, 6, rows, 6, DATAMUNGE_STATS_COX_TIES_BRESLOW, &fit), DATAMUNGE_RUNTIME_ERROR);
    CHECK_STR(datamunge_last_error(), "cox_ph: a covariate is constant or cannot be scaled");
  }
  for (i = 0; i < 6; ++i) d[i].event = false;
  for (i = 0; i < 6; ++i) rows[i] = datamunge_cvec_f64_of(&c[i], 1);
  CHECK_STATUS(datamunge_stats_cox_ph(d, 6, rows, 6, DATAMUNGE_STATS_COX_TIES_EFRON, &fit), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "cox_ph: at least one event is required");
}

static void test_plot(void) {
  datamunge_stats_SurvivalObservation d[3];
  datamunge_stats_KaplanMeierEstimate e[2];
  datamunge_plot_RPlot* plot = NULL;
  datamunge_plot_PlotBuilder pb;
  datamunge_plot_PlotView v;
  d[0] = ob(1, 1), d[1] = ob(2, 0), d[2] = ob(3, 1);
  CHECK_OK(datamunge_stats_kaplan_meier(d, 3, &e[0]));
  CHECK_OK(datamunge_stats_kaplan_meier(d, 2, &e[1]));
  CHECK_OK(datamunge_plot_RPlot_create(&plot));
  pb = datamunge_plot_RPlot_builder(plot);
  CHECK_OK(datamunge_stats_kaplan_meier_plot(&pb, e, 2, NULL, 0));
  datamunge_plot_RPlot_view(plot, &v);
  CHECK(v.n_series == 4);
  CHECK(v.series[0].nx == 7 && v.series[0].label.size == 7 && memcmp(v.series[0].label.data, "Group 1", 7) == 0);
  CHECK(v.series[1].kind == DATAMUNGE_PLOT_KIND_SCATTER && v.series[1].nx == 1);
  CHECK(v.settings->y_max == 1.17);
  CHECK_STATUS(datamunge_stats_kaplan_meier_plot(&pb, e, 0, NULL, 0), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "survival plot: empty estimates or label count mismatch");
  datamunge_plot_RPlot_free(plot);
  datamunge_stats_KaplanMeierEstimate_clear(&e[0]);
  datamunge_stats_KaplanMeierEstimate_clear(&e[1]);
}

int main(void) {
  test_kaplan_meier();
  test_prentice_wilcoxon();
  test_cox();
  test_plot();
  return check_finish();
}
