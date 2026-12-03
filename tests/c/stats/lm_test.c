/* C tests for datamunge/stats/lm.h. */
#include <datamunge/base/alloc.h>
#include <datamunge/stats/lm.h>

#include <math.h>
#include <string.h>

#include "../check.h"

/* y = 1 + 2 x + e on x = 0..5 with e = (+.1, -.1, -.1, +.1, +.1, -.1). */
static const double X[12] = {1, 0, 1, 1, 1, 2, 1, 3, 1, 4, 1, 5};
static const double Y[6] = {1.1, 2.9, 4.9, 7.1, 9.1, 10.9};

static datamunge_stats_LmDesign dense_design(void) {
  datamunge_stats_LmDesign d;
  memset(&d, 0, sizeof d);
  d.rows = 6;
  d.cols = 2;
  d.dense = X;
  return d;
}

static void test_fit(void) {
  const datamunge_stats_LmDesign d = dense_design();
  const datamunge_linalg_SolverOptions solver = {1e-12, 1000};
  datamunge_stats_LmFit f;
  double h = 0, lo[2], hi[2], fit[2], se[2], plo[2], phi[2];
  const double x0[4] = {1, 2.5, 1, 10};
  size_t i;
  CHECK_OK(datamunge_stats_lm_fit(&d, Y, Y, NULL, NULL, 1, solver, 1, &f));
  CHECK(f.observations == 6 && f.rank == 2 && f.degrees_of_freedom == 4);
  CHECK_NEAR(f.coefficients[1], 1.9942857142857144, 1e-12);
  for (i = 0; i < 6; ++i) {
    CHECK_NEAR(f.fitted[i] + f.residuals[i], Y[i], 1e-12);
    h += f.leverage[i];
  }
  CHECK_NEAR(h, 2.0, 1e-12); /* trace of the hat matrix is p */
  CHECK(f.r_squared > 0.99 && f.adjusted_r_squared < f.r_squared);
  CHECK_NEAR(f.f_statistic, f.t_values[1] * f.t_values[1], 1e-6 * f.f_statistic);
  CHECK_NEAR(f.sigma * f.sigma, f.sigma2, 1e-15);

  CHECK_OK(datamunge_stats_lm_confidence_intervals(f.coefficients, f.standard_errors, 2, 4, 0.95, lo, hi));
  CHECK(lo[1] < f.coefficients[1] && hi[1] > f.coefficients[1]);
  CHECK_OK(datamunge_stats_lm_predict(x0, 2, 2, f.coefficients, f.xtx_inverse, f.sigma2, 4,
                                      DATAMUNGE_STATS_PREDICTION_INTERVAL_PREDICTION, 0.95, fit, se, plo, phi));
  CHECK_NEAR(fit[0], f.coefficients[0] + 2.5 * f.coefficients[1], 1e-12);
  CHECK(se[1] > se[0] && plo[0] < fit[0] && phi[0] > fit[0]);
  {
    const double xs[2] = {2.5, NAN};
    double out[2];
    CHECK_OK(datamunge_stats_lm_predict_dense(xs, 1, 1, f.coefficients, 1, out));
    CHECK_NEAR(out[0], fit[0], 1e-12);
    CHECK_STATUS(datamunge_stats_lm_predict_dense(xs, 2, 1, f.coefficients, 1, out), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "LM: prediction values must be finite");
  }
  {
    const double ll = datamunge_stats_lm_log_likelihood(NULL, 0, 6, f.sigma2 * 4);
    CHECK_NEAR(datamunge_stats_lm_aic(ll, 2), -2 * ll + 6, 1e-12);
    CHECK_NEAR(datamunge_stats_lm_bic(ll, 6, 2), -2 * ll + log(6.0) * 3, 1e-12);
  }
  {
    const size_t groups[1] = {1};
    datamunge_stats_AnovaRow rows[2];
    CHECK_OK(datamunge_stats_lm_anova(&d, Y, 1, groups, 1, f.sigma2, 4, solver, 1, rows));
    CHECK(rows[0].degrees_of_freedom == 1 && rows[1].degrees_of_freedom == 4);
    CHECK_NEAR(rows[0].f_value, f.f_statistic, 1e-9 * f.f_statistic);
    CHECK_NEAR(rows[1].sum_sq, f.sigma2 * 4, 1e-12);
  }
  {
    char* text = NULL;
    const datamunge_text names[2] = {{"(Intercept)", 11}, {"x", 1}};
    const datamunge_text formula = {"y ~ x", 5};
    CHECK_OK(datamunge_stats_lm_summary(formula, names, &f, 1, &text));
    CHECK_CONTAINS(text, "Call:\nlm(formula = y ~ x)");
    CHECK_CONTAINS(text, "on 4 degrees of freedom");
    CHECK_CONTAINS(text, "F-statistic:");
    datamunge_free(text);
  }
  {
    datamunge_plot_RPlot* plot = NULL;
    datamunge_plot_PlotBuilder b;
    datamunge_plot_PlotView view;
    const size_t rows[6] = {0, 1, 2, 3, 4, 5};
    CHECK_OK(datamunge_plot_RPlot_create(&plot));
    b = datamunge_plot_RPlot_builder(plot);
    CHECK_OK(datamunge_stats_lm_plot_residuals_vs_fitted(&b, &f, rows));
    datamunge_plot_RPlot_view(plot, &view);
    CHECK(view.n_ablines == 1 && view.n_series == 5); /* points, smoother, three labels */
    CHECK(view.title.size == 19);
    datamunge_plot_RPlot_free(plot);
    CHECK_OK(datamunge_plot_RPlot_create(&plot));
    b = datamunge_plot_RPlot_builder(plot);
    CHECK_OK(datamunge_stats_lm_plot_normal_qq(&b, &f, rows));
    CHECK_OK(datamunge_stats_lm_plot_scale_location(&b, &f, rows));
    CHECK_OK(datamunge_stats_lm_plot_residuals_vs_leverage(&b, &f, rows));
    datamunge_plot_RPlot_free(plot);
  }
  datamunge_stats_LmFit_free(&f);
  CHECK(f.coefficients == NULL);
}

static void test_sparse_and_errors(void) {
  /* The dense design above in CSR. */
  const size_t row_ptr[7] = {0, 1, 3, 5, 7, 9, 11};
  const size_t col_idx[11] = {0, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1};
  const double values[11] = {1, 1, 1, 1, 2, 1, 3, 1, 4, 1, 5};
  const datamunge_linalg_SolverOptions solver = {1e-14, 1000};
  datamunge_stats_LmDesign d;
  datamunge_stats_LmFit f, g;
  datamunge_stats_NestedAnova a;
  memset(&d, 0, sizeof d);
  d.rows = 6;
  d.cols = 2;
  d.row_ptr = row_ptr;
  d.col_idx = col_idx;
  d.values = values;
  CHECK_OK(datamunge_stats_lm_fit(&d, Y, Y, NULL, NULL, 1, solver, 1, &f));
  d = dense_design();
  CHECK_OK(datamunge_stats_lm_fit(&d, Y, Y, NULL, NULL, 1, solver, 1, &g));
  CHECK_NEAR(f.coefficients[1], g.coefficients[1], 1e-9);
  CHECK_NEAR(f.leverage[0], g.leverage[0], 1e-9);
  datamunge_stats_LmFit_free(&f);
  datamunge_stats_LmFit_free(&g);

  CHECK_OK(datamunge_stats_lm_nested_anova(6, 5, 10, 6, 4, 4, &a));
  CHECK(a.df == 1);
  CHECK_NEAR(a.f_value, 6.0, 1e-12);
  CHECK_STATUS(datamunge_stats_lm_nested_anova(6, 5, 10, 7, 4, 4, &a), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "anova: the models were fit to different numbers of rows");
  CHECK_STATUS(datamunge_stats_lm_nested_anova(6, 4, 10, 6, 4, 4, &a), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "anova: the full model must have fewer residual degrees of freedom");
  d.rows = 2; /* n <= p */
  CHECK_STATUS(datamunge_stats_lm_fit(&d, Y, Y, NULL, NULL, 1, solver, 1, &f), DATAMUNGE_INVALID_ARGUMENT);
}

int main(void) {
  test_fit();
  test_sparse_and_errors();
  return check_finish();
}
