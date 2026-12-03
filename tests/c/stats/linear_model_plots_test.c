/* C tests for stats/linear_model_plots.h. */
#include <datamunge/stats/linear_model_plots.h>

#include <math.h>
#include <string.h>

#include "../check.h"

static int text_is(datamunge_text t, const char* s) { return t.size == strlen(s) && memcmp(t.data, s, t.size) == 0; }

int main(void) {
  const double x[4] = {1, 2, 3, 4}, y[4] = {3, 5, 7, 9}, same[4] = {2, 2, 2, 2};
  const double runs[8] = {-1, -1, 1, -1, -1, 1, 1, 1}, fy[4] = {10, 14, 12, 16}, bad_runs[2] = {0.5, 1};
  const double origin[2] = {0, 0}, corner[2] = {1, 1};
  const double fitted[4] = {1, 2.718281828459045, 7.38905609893065, -1}, stud[4] = {1, 2.718281828459045, 7.38905609893065, 2};
  const double design[10] = {1, 0, 1, 1, 1, 2, 1, 3, 1, 4}, res[5] = {1, -1, 0, 1, -1};
  const double resp[6] = {1.2, 2.5, 0.8, 3.1, 1.7, 2.2}, ones[6] = {1, 1, 1, 1, 1, 1};
  const double acf_res[8] = {0.5, -0.2, 0.3, -0.7, 0.1, 0.4, -0.3, 0.2};
  const datamunge_text no_labels[1] = {{"", 0}};
  datamunge_cvec_f64 rows[6];
  datamunge_stats_LineCoefficients line;
  datamunge_stats_SpreadLevel sl = {0};
  datamunge_stats_InfluenceMeasures im = {0};
  datamunge_stats_BoxCoxProfile bc = {0};
  datamunge_stats_FactorialEffects fe = {0};
  datamunge_stats_EffectCurveView ev;
  datamunge_stats_MarginalMeansView mv;
  datamunge_plot_RPlot* rp = NULL;
  datamunge_plot_PlotBuilder b;
  datamunge_plot_PlotView v;
  double spv;
  size_t i;

  /* Passing-Bablok on an exact line. */
  CHECK_OK(datamunge_stats_passing_bablok_regression(x, 4, y, 4, &line));
  CHECK_NEAR(line.slope, 2, 1e-15);
  CHECK_NEAR(line.intercept, 1, 1e-15);
  CHECK_STATUS(datamunge_stats_passing_bablok_regression(x, 4, y, 3, &line), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "passing_bablok_regression: sizes differ");
  CHECK_STATUS(datamunge_stats_passing_bablok_regression(same, 4, y, 4, &line), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "passing_bablok_regression: no pair with distinct x");

  /* 2^2 factorial, first-order model: (F'F)^{-1} = I / 4. */
  CHECK_OK(datamunge_stats_scaled_prediction_variance(datamunge_cmat_f64_of(runs, 4, 2),
                                                      DATAMUNGE_STATS_DESIGN_FIRST_ORDER, origin, 2, &spv));
  CHECK_NEAR(spv, 1, 1e-14);
  CHECK_OK(datamunge_stats_scaled_prediction_variance(datamunge_cmat_f64_of(runs, 4, 2),
                                                      DATAMUNGE_STATS_DESIGN_FIRST_ORDER, corner, 2, &spv));
  CHECK_NEAR(spv, 3, 1e-14);
  CHECK_STATUS(datamunge_stats_scaled_prediction_variance(datamunge_cmat_f64_of(runs, 4, 2),
                                                          DATAMUNGE_STATS_DESIGN_SECOND_ORDER, corner, 2, &spv),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "scaled_prediction_variance: fewer runs than model terms");
  CHECK_STATUS(datamunge_stats_scaled_prediction_variance(datamunge_cmat_f64_of(runs, 4, 2),
                                                          DATAMUNGE_STATS_DESIGN_FIRST_ORDER, corner, 1, &spv),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "scaled_prediction_variance: one coordinate per factor");

  /* Spread-level: log fitted = log |residual| = 0, 1, 2 (the fourth case is not usable). */
  CHECK_OK(datamunge_stats_spread_level(fitted, stud, 4, &sl));
  CHECK(sl.count == 3);
  CHECK_NEAR(sl.slope, 1, 1e-14);
  CHECK_NEAR(sl.intercept, 0, 1e-14);
  CHECK_NEAR(sl.power, 0, 1e-14);
  CHECK_STATUS(datamunge_stats_spread_level(fitted, stud, 2, &sl), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "spread_level: fewer than three usable cases");
  CHECK(sl.count == 3);

  /* Influence of a straight-line fit at x = 0..4: leverage 1/5 + (x - 2)^2 / 10. */
  for (i = 0; i < 5; ++i) rows[i] = datamunge_cvec_f64_of(design + 2 * i, 2);
  CHECK_OK(datamunge_stats_influence_measures(rows, 5, 2, res, 0, &im));
  CHECK(im.n == 5 && im.p == 2);
  CHECK_NEAR(im.leverage[0], 0.6, 1e-14);
  CHECK_NEAR(im.leverage[1], 0.3, 1e-14);
  CHECK_NEAR(im.leverage[2], 0.2, 1e-14);
  CHECK_NEAR(im.dffits[1], im.studentized[1] * sqrt(0.3 / 0.7), 1e-14);
  CHECK(im.cooks[2] == 0);
  CHECK_STATUS(datamunge_stats_influence_measures(rows, 3, 2, res, 0, &im), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "influence_measures: too few residual degrees of freedom");
  CHECK_STATUS(datamunge_stats_influence_measures(rows, 5, 2, res, 4, &im), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "influence_measures: one label per fitted row");

  /* Box-Cox profile of an intercept-only model. */
  for (i = 0; i < 6; ++i) rows[i] = datamunge_cvec_f64_of(ones + i, 1);
  CHECK_OK(datamunge_stats_box_cox_profile(rows, 6, resp, -2, 2, 41, 0.95, &bc));
  CHECK(bc.count == 41 && bc.lambda[0] == -2 && bc.lambda[40] == 2);
  CHECK(bc.estimate > -2 && bc.estimate < 2);
  CHECK_NEAR(bc.cutoff, 3.841458820694124 / 2, 1e-9);
  CHECK(isnan(bc.lower) || bc.lower < bc.estimate);
  CHECK_STATUS(datamunge_stats_box_cox_profile(rows, 6, resp, 2, -2, 41, 0.95, &bc), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "box_cox_profile: invalid grid");
  CHECK_STATUS(datamunge_stats_box_cox_profile(rows, 6, res, -2, 2, 41, 0.95, &bc), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "box_cox_profile: the response must be positive");

  /* 2^2 factorial effects: A = 4, B = 2, AB = 0. */
  CHECK_OK(datamunge_stats_factorial_effects(datamunge_cmat_f64_of(runs, 4, 2), fy, 4, NULL, 0, 0, &fe));
  CHECK(fe.count == 3);
  CHECK_STR(fe.labels[0], "A");
  CHECK_STR(fe.labels[1], "B");
  CHECK_STR(fe.labels[2], "AB");
  CHECK_NEAR(fe.effects[0], 4, 1e-14);
  CHECK_NEAR(fe.effects[1], 2, 1e-14);
  CHECK_NEAR(fe.effects[2], 0, 1e-14);
  CHECK_STATUS(datamunge_stats_factorial_effects(datamunge_cmat_f64_of(bad_runs, 2, 1), fy, 2, NULL, 0, 0, &fe),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "factorial_effects: entries must be ±1");
  CHECK_STATUS(datamunge_stats_factorial_effects(datamunge_cmat_f64_of(runs, 4, 2), fy, 3, NULL, 0, 0, &fe),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "factorial_effects: design shape");

  /* Figures. */
  CHECK_OK(datamunge_plot_RPlot_create(&rp));
  b = datamunge_plot_RPlot_builder(rp);
  CHECK_OK(datamunge_stats_plot_line_fits(&b, x, 4, y, 4, datamunge_text_of("a"), datamunge_text_of("b"), 1.0));
  datamunge_plot_RPlot_view(rp, &v);
  CHECK(text_is(v.title, "Method comparison") && text_is(v.x_label, "a") && text_is(v.y_label, "b"));
  CHECK(v.n_series == 6); /* scatter, identity, OLS, Deming, Passing-Bablok, Theil-Sen */
  datamunge_plot_RPlot_free(rp);

  CHECK_OK(datamunge_plot_RPlot_create(&rp));
  b = datamunge_plot_RPlot_builder(rp);
  CHECK_OK(datamunge_stats_plot_residual_acf(&b, acf_res, 8, 0, 0.25));
  datamunge_plot_RPlot_view(rp, &v);
  CHECK(text_is(v.title, "Residual autocorrelation") && text_is(v.y_label, "ACF"));
  CHECK(v.subtitle.size > 12 && memcmp(v.subtitle.data + v.subtitle.size - 12, ", p = 0.2500", 12) == 0);
  CHECK_OK(datamunge_stats_plot_spread_level(&b, sl.log_fitted, sl.count, sl.log_abs_residual, sl.count,
                                             sl.intercept, sl.slope, sl.power));
  datamunge_plot_RPlot_view(rp, &v);
  CHECK(text_is(v.subtitle, "slope 1.000, suggested power transformation 0.00"));
  CHECK_OK(datamunge_stats_plot_box_cox(&b, bc.lambda, bc.count, bc.log_likelihood, bc.count, bc.estimate, bc.lower,
                                        bc.upper, bc.cutoff));
  datamunge_plot_RPlot_view(rp, &v);
  CHECK(text_is(v.title, "Box–Cox profile"));
  CHECK_STATUS(datamunge_stats_plot_influence_bubble(&b, im.leverage, im.studentized, im.cooks, 5, 2, no_labels, 1),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_influence_bubble: one label per case");
  datamunge_plot_RPlot_free(rp);

  CHECK_OK(datamunge_plot_RPlot_create(&rp));
  b = datamunge_plot_RPlot_builder(rp);
  CHECK_STATUS(datamunge_stats_plot_residual_acf(&b, acf_res, 2, 0, NAN), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_residual_acf: need at least three residuals");
  CHECK_STATUS(datamunge_stats_plot_coefficients(&b, NULL, 0), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_coefficients: no coefficients");
  CHECK_STATUS(datamunge_stats_plot_box_cox(&b, NULL, 0, NULL, 0, 0, NAN, NAN, 1), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_box_cox: empty profile");
  memset(&ev, 0, sizeof ev);
  CHECK_STATUS(datamunge_stats_plot_effect(&b, &ev), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_effect: empty effect");
  memset(&mv, 0, sizeof mv);
  CHECK_STATUS(datamunge_stats_plot_marginal_means(&b, &mv), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_marginal_means: no levels");
  CHECK_STATUS(datamunge_stats_plot_influence_bubble(&b, NULL, NULL, NULL, 0, 2, NULL, 0), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_influence_bubble: no cases");
  CHECK_STATUS(datamunge_stats_plot_isotonic(&b, x, 4, y, 3, NULL, 0), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "plot_isotonic: one response per predictor value");
  datamunge_plot_RPlot_view(rp, &v);
  CHECK(v.n_series == 0);

  /* An effect curve of a numeric predictor: ribbon then line. */
  {
    const double ex[3] = {0, 1, 2}, est[3] = {1, 2, 3}, lo[3] = {0.5, 1.5, 2.5}, hi[3] = {1.5, 2.5, 3.5};
    ev.term = datamunge_text_of("x"), ev.x = ex, ev.n = 3, ev.estimate = est, ev.n_estimate = 3;
    ev.lower = lo, ev.n_lower = 3, ev.upper = hi, ev.n_upper = 3;
    CHECK_OK(datamunge_stats_plot_effect(&b, &ev));
    datamunge_plot_RPlot_view(rp, &v);
    CHECK(text_is(v.title, "Effect of x") && text_is(v.y_label, "Fitted mean") && v.n_series == 2);
  }
  datamunge_plot_RPlot_free(rp);

  datamunge_stats_SpreadLevel_clear(&sl);
  datamunge_stats_InfluenceMeasures_clear(&im);
  datamunge_stats_BoxCoxProfile_clear(&bc);
  datamunge_stats_FactorialEffects_clear(&fe);
  return check_finish();
}
