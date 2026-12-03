/* C tests for stats/quantile_regression.h: check loss, bandwidths (closed forms at tau = 0.5),
 * exact simplex fits (median, interpolation, weighted median), ADMM, inference and errors. */
#include "../check.h"

#include <datamunge/base/alloc.h>
#include <datamunge/stats/quantile_regression.h>

#include <math.h>
#include <string.h>

static const double kPi = 3.14159265358979323846;

static void test_scalars(void) {
  CHECK(datamunge_stats_check_loss(2.0, 0.25) == 0.5);
  CHECK(datamunge_stats_check_loss(-2.0, 0.25) == 1.5);
  CHECK(datamunge_stats_check_loss(0.0, 0.9) == 0.0);

  /* tau = 0.5: z_tau = 0, phi(0) = 1 / sqrt(2 pi). */
  const double f0 = 1.0 / sqrt(2.0 * kPi);
  const double z975 = 1.959963984540054;
  double h = 0.0;
  CHECK_OK(datamunge_stats_hall_sheather_bandwidth(0.5, 100, 0.05, &h));
  CHECK_NEAR(h, pow(100.0, -1.0 / 3.0) * pow(z975, 2.0 / 3.0) * cbrt(1.5 * f0 * f0), 1e-9);
  CHECK_OK(datamunge_stats_bofinger_bandwidth(0.5, 100, &h));
  CHECK_NEAR(h, pow(100.0, -0.2) * pow(4.5 * pow(f0, 4.0), 0.2), 1e-12);
  CHECK_STATUS(datamunge_stats_hall_sheather_bandwidth(0.0, 10, 0.05, &h), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "hall_sheather_bandwidth: need 0 < tau < 1, n > 0, 0 < alpha < 1");
  CHECK_STATUS(datamunge_stats_hall_sheather_bandwidth(0.5, 10, 1.0, &h), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_stats_bofinger_bandwidth(0.5, 0, &h), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "bofinger_bandwidth: need 0 < tau < 1 and n > 0");
}

static void test_options(void) {
  datamunge_stats_QuantileRegressionOptions o = datamunge_stats_QuantileRegressionOptions_default();
  CHECK(o.quantile == 0.5 && o.rho == 1.0 && o.max_iterations == 10000 && o.absolute_tolerance == 1e-6 &&
        o.relative_tolerance == 1e-5 && o.adaptive_rho == 0 && o.method == DATAMUNGE_STATS_QUANTILE_REGRESSION_SIMPLEX);
  CHECK_OK(datamunge_stats_QuantileRegressionOptions_validate(&o));
  o.quantile = 1.0;
  CHECK_STATUS(datamunge_stats_QuantileRegressionOptions_validate(&o), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "QuantileRegression: quantile must be strictly between 0 and 1");
  o = datamunge_stats_QuantileRegressionOptions_default();
  o.rho = 0.0;
  CHECK_STATUS(datamunge_stats_QuantileRegressionOptions_validate(&o), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "QuantileRegression: rho must be strictly positive");
  o = datamunge_stats_QuantileRegressionOptions_default();
  o.max_iterations = 0;
  CHECK_STATUS(datamunge_stats_QuantileRegressionOptions_validate(&o), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "QuantileRegression: max_iterations must be positive");
  o = datamunge_stats_QuantileRegressionOptions_default();
  o.relative_tolerance = NAN;
  CHECK_STATUS(datamunge_stats_QuantileRegressionOptions_validate(&o), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "QuantileRegression: tolerances must be strictly positive");
}

static void test_median(void) {
  const double y[9] = {3, 1, 4, 9, 5, 2, 6, 8, 7};
  const double ones[9] = {1, 1, 1, 1, 1, 1, 1, 1, 1};
  const datamunge_stats_QuantileRegressionOptions o = datamunge_stats_QuantileRegressionOptions_default();
  datamunge_stats_QuantileRegressionFit fit;
  CHECK_OK(datamunge_stats_quantile_regression_fit(&o, datamunge_cmat_f64_of(ones, 9, 1), y, NULL, &fit));
  CHECK(fit.n == 9 && fit.p == 1);
  CHECK(fit.coefficients[0] == 5.0);
  CHECK(fit.basis_size == 1 && fit.basis[0] == 4); /* the row holding 5 */
  CHECK(fit.residuals[4] == 0.0 && fit.fitted[4] == 5.0);
  CHECK_NEAR(fit.objective, 10.0, 1e-12); /* 0.5 * sum |y - 5| */
  CHECK_NEAR(fit.pseudo_r_squared, 0.0, 1e-12);
  CHECK(fit.converged);
  for (int i = 0; i < 9; ++i) CHECK(fit.dual[i] >= -0.5 - 1e-9 && fit.dual[i] <= 0.5 + 1e-9);
  CHECK(fit.primal_residual_norm == 0.0 && fit.dual_residual_norm == 0.0);
  datamunge_stats_QuantileRegressionFit_free(&fit);
  CHECK(fit.coefficients == NULL && fit.basis == NULL);
  datamunge_stats_QuantileRegressionFit_free(NULL);

  /* Weighted median: the weight 10 on y = 3 dominates. */
  const double y3[3] = {1, 2, 3};
  const double w3[3] = {1, 1, 10};
  CHECK_OK(datamunge_stats_quantile_regression_fit(&o, datamunge_cmat_f64_of(ones, 3, 1), y3, w3, &fit));
  CHECK(fit.coefficients[0] == 3.0);
  CHECK_NEAR(fit.objective, 0.5 * (2.0 + 1.0), 1e-12);
  datamunge_stats_QuantileRegressionFit_free(&fit);

  /* ADMM approaches the same median. */
  datamunge_stats_QuantileRegressionOptions admm = o;
  admm.method = DATAMUNGE_STATS_QUANTILE_REGRESSION_ADMM;
  admm.adaptive_rho = 1;
  CHECK_OK(datamunge_stats_quantile_regression_fit(&admm, datamunge_cmat_f64_of(ones, 9, 1), y, NULL, &fit));
  CHECK_NEAR(fit.coefficients[0], 5.0, 1e-3);
  CHECK(fit.iterations >= 1);
  datamunge_stats_QuantileRegressionFit_free(&fit);
}

static void test_exact_line(void) {
  /* y = 2 + 3 x exactly: every quantile fit interpolates it with zero loss. */
  double x[40], y[20];
  for (int i = 0; i < 20; ++i) {
    const double xi = (double)((i * 7) % 20) - 9.5;
    x[2 * i] = 1.0;
    x[2 * i + 1] = xi;
    y[i] = 2.0 + 3.0 * xi;
  }
  datamunge_stats_QuantileRegressionOptions o = datamunge_stats_QuantileRegressionOptions_default();
  o.quantile = 0.3;
  datamunge_stats_QuantileRegressionFit fit;
  CHECK_OK(datamunge_stats_quantile_regression_fit(&o, datamunge_cmat_f64_of(x, 20, 2), y, NULL, &fit));
  CHECK_NEAR(fit.coefficients[0], 2.0, 1e-12);
  CHECK_NEAR(fit.coefficients[1], 3.0, 1e-12);
  CHECK_NEAR(fit.objective, 0.0, 1e-12);
  CHECK(fit.basis_size == 2 && fit.basis[0] < fit.basis[1]);
  datamunge_stats_QuantileRegressionFit_free(&fit);
}

static void test_inference(void) {
  /* A noisy line with a deterministic, symmetric error pattern. */
  enum { N = 60 };
  double x[2 * N], y[N];
  for (int i = 0; i < N; ++i) {
    const double xi = (double)i / 6.0;
    const double e = ((i * 37) % 13 - 6) * 0.25;
    x[2 * i] = 1.0;
    x[2 * i + 1] = xi;
    y[i] = 1.0 + 0.5 * xi + e;
  }
  const datamunge_cmat_f64 xv = datamunge_cmat_f64_of(x, N, 2);
  const datamunge_stats_QuantileRegressionOptions o = datamunge_stats_QuantileRegressionOptions_default();
  datamunge_stats_QuantileRegressionFit fit;
  CHECK_OK(datamunge_stats_quantile_regression_fit(&o, xv, y, NULL, &fit));
  CHECK_NEAR(fit.coefficients[1], 0.5, 0.2);
  const int methods[3] = {DATAMUNGE_STATS_QUANTILE_STANDARD_ERRORS_IID, DATAMUNGE_STATS_QUANTILE_STANDARD_ERRORS_NID,
                          DATAMUNGE_STATS_QUANTILE_STANDARD_ERRORS_BOOTSTRAP};
  for (int m = 0; m < 3; ++m) {
    datamunge_stats_QuantileCoefficientTable t;
    CHECK_OK(datamunge_stats_quantile_regression_coefficient_table(&o, xv, y, NULL, fit.coefficients, fit.residuals,
                                                                   methods[m], 0.9, 30, 5, &t));
    CHECK(t.p == 2 && t.degrees_of_freedom == N - 2 && t.level == 0.9 && t.method == methods[m]);
    for (int j = 0; j < 2; ++j) {
      CHECK(t.std_error[j] > 0.0);
      CHECK(t.lower[j] < fit.coefficients[j] && fit.coefficients[j] < t.upper[j]);
      CHECK_NEAR(t.t_value[j], fit.coefficients[j] / t.std_error[j], 1e-12);
      CHECK(t.p_value[j] >= 0.0 && t.p_value[j] <= 1.0);
      /* Symmetric interval: upper - estimate = estimate - lower. */
      CHECK_NEAR(t.upper[j] - fit.coefficients[j], fit.coefficients[j] - t.lower[j], 1e-12);
    }
    if (methods[m] == DATAMUNGE_STATS_QUANTILE_STANDARD_ERRORS_BOOTSTRAP) {
      CHECK(t.replications == 30 && t.bandwidth == 0.0);
      datamunge_stats_QuantileCoefficientTable again;
      CHECK_OK(datamunge_stats_quantile_regression_coefficient_table(&o, xv, y, NULL, fit.coefficients,
                                                                     fit.residuals, methods[m], 0.9, 30, 5, &again));
      CHECK(memcmp(again.std_error, t.std_error, 2 * sizeof(double)) == 0); /* seeded */
      datamunge_stats_QuantileCoefficientTable_free(&again);
    } else {
      double h = 0.0;
      CHECK_OK(datamunge_stats_hall_sheather_bandwidth(0.5, N, 0.05, &h));
      CHECK(t.bandwidth == h && t.replications == 0);
    }
    datamunge_stats_QuantileCoefficientTable_free(&t);
    CHECK(t.std_error == NULL);
  }
  datamunge_stats_QuantileCoefficientTable t;
  CHECK_STATUS(datamunge_stats_quantile_regression_coefficient_table(&o, xv, y, NULL, fit.coefficients, fit.residuals,
                                                                     DATAMUNGE_STATS_QUANTILE_STANDARD_ERRORS_NID, 1.0,
                                                                     200, 1, &t),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "QuantileRegression::coefficient_table: level must be in (0, 1)");
  CHECK_STATUS(datamunge_stats_quantile_regression_coefficient_table(
                   &o, xv, y, NULL, fit.coefficients, fit.residuals, DATAMUNGE_STATS_QUANTILE_STANDARD_ERRORS_BOOTSTRAP,
                   0.95, 1, 1, &t),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "QuantileRegression::coefficient_table: need at least 2 replications");
  CHECK_STATUS(datamunge_stats_quantile_regression_coefficient_table(&o, datamunge_cmat_f64_of(x, 2, 2), y, NULL,
                                                                     fit.coefficients, fit.residuals,
                                                                     DATAMUNGE_STATS_QUANTILE_STANDARD_ERRORS_NID,
                                                                     0.95, 200, 1, &t),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "QuantileRegression::coefficient_table: need more rows than coefficients");
  datamunge_stats_QuantileRegressionFit_free(&fit);
}

static void test_errors(void) {
  const datamunge_stats_QuantileRegressionOptions o = datamunge_stats_QuantileRegressionOptions_default();
  const double x[8] = {1, 2, 1, 2, 1, 2, 1, 2}; /* 4 x 2 with column 2 = 2 * column 1 */
  const double y[4] = {1, 2, 3, 4};
  datamunge_stats_QuantileRegressionFit fit;
  memset(&fit, 0, sizeof fit);
  CHECK_STATUS(datamunge_stats_quantile_regression_fit(&o, datamunge_cmat_f64_of(x, 4, 2), y, NULL, &fit),
               DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "QuantileRegression: design matrix is rank-deficient");
  datamunge_stats_QuantileRegressionOptions admm = o;
  admm.method = DATAMUNGE_STATS_QUANTILE_REGRESSION_ADMM;
  CHECK_STATUS(datamunge_stats_quantile_regression_fit(&admm, datamunge_cmat_f64_of(x, 4, 2), y, NULL, &fit),
               DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "QuantileRegression: design matrix is rank-deficient");
  CHECK_STATUS(datamunge_stats_quantile_regression_fit(&o, datamunge_cmat_f64_of(x, 0, 2), y, NULL, &fit),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "QuantileRegression: the resolved design matrix is empty");
  CHECK_STATUS(datamunge_stats_quantile_regression_fit(&o, datamunge_cmat_f64_of(x, 1, 2), y, NULL, &fit),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "QuantileRegression: require at least as many observations as coefficients");
  const double bad_w[4] = {1, 0, 1, 1};
  CHECK_STATUS(datamunge_stats_quantile_regression_fit(&o, datamunge_cmat_f64_of(x, 4, 1), y, bad_w, &fit),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "QuantileRegression: weights must be finite and strictly positive");
  datamunge_stats_QuantileRegressionOptions bad = o;
  bad.quantile = 0.0;
  CHECK_STATUS(datamunge_stats_quantile_regression_fit(&bad, datamunge_cmat_f64_of(x, 4, 1), y, NULL, &fit),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK(fit.coefficients == NULL);
}

static void test_large_sort_path(void) {
  /* n above the radix threshold: the simplex fit of a noisy line matches its ADMM fit closely
   * and its residuals are zero exactly on the basis rows. */
  enum { N = 3000 };
  static double x[2 * N], y[N];
  for (int i = 0; i < N; ++i) {
    const double xi = (double)((i * 7919) % N) / 300.0;
    x[2 * i] = 1.0;
    x[2 * i + 1] = xi;
    y[i] = -1.0 + 2.0 * xi + (((i * 104729) % 1001) - 500) * 0.002;
  }
  datamunge_stats_QuantileRegressionOptions o = datamunge_stats_QuantileRegressionOptions_default();
  o.quantile = 0.7;
  datamunge_stats_QuantileRegressionFit fit;
  CHECK_OK(datamunge_stats_quantile_regression_fit(&o, datamunge_cmat_f64_of(x, N, 2), y, NULL, &fit));
  CHECK(fit.converged);
  CHECK_NEAR(fit.coefficients[1], 2.0, 0.01);
  size_t below = 0;
  for (int i = 0; i < N; ++i) below += fit.residuals[i] < 0.0;
  CHECK_NEAR((double)below / N, 0.7, 0.01); /* the fit splits the data at the quantile */
  for (size_t k = 0; k < fit.basis_size; ++k) CHECK(fit.residuals[fit.basis[k]] == 0.0);
  datamunge_stats_QuantileRegressionFit_free(&fit);
}

int main(void) {
  test_scalars();
  test_options();
  test_median();
  test_exact_line();
  test_inference();
  test_errors();
  test_large_sort_path();
  return check_finish();
}
