/* C tests for datamunge/stats/time_series.h. */
#include <datamunge/stats/time_series.h>

#include <datamunge/base/alloc.h>

#include "../check.h"

/* Naive forecaster: repeats the last value. */
static datamunge_status naive(const double* history, size_t length, size_t horizon, double** forecast,
                              size_t* forecast_count, void* userdata) {
  int* calls = (int*)userdata;
  ++*calls;
  double* f = (double*)datamunge_alloc(horizon * sizeof(double));
  if (!f) return datamunge_error(DATAMUNGE_NO_MEMORY, "oom");
  for (size_t h = 0; h < horizon; ++h) f[h] = history[length - 1];
  *forecast = f;
  *forecast_count = horizon;
  return DATAMUNGE_OK;
}

static datamunge_status failing(const double* history, size_t length, size_t horizon, double** forecast,
                                size_t* forecast_count, void* userdata) {
  (void)history, (void)length, (void)horizon, (void)forecast, (void)forecast_count, (void)userdata;
  return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "forecaster failed");
}

int main(void) {
  const double x[] = {1, 4, 9, 16, 25};
  double* out = NULL;
  size_t count = 0;
  CHECK_OK(datamunge_stats_difference(x, 5, 1, 2, &out, &count));
  CHECK(count == 3 && out[0] == 2 && out[1] == 2 && out[2] == 2);
  datamunge_free(out);
  CHECK_OK(datamunge_stats_difference(x, 5, 2, 1, &out, &count));
  CHECK(count == 3 && out[0] == 8 && out[2] == 16);
  datamunge_free(out);
  CHECK_STATUS(datamunge_stats_difference(x, 5, 0, 1, &out, &count), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "difference: lag must be at least 1");
  CHECK_STATUS(datamunge_stats_difference(x, 5, 2, 3, &out, &count), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "difference: series too short");

  /* ACF of 1..4: mean 2.5, c0 = 5; r1 = (-1.5*-0.5 + -0.5*0.5 + 0.5*1.5)/5 = 0.25. */
  const double s[] = {1, 2, 3, 4};
  CHECK_OK(datamunge_stats_acf(s, 4, 2, &out));
  CHECK(out[0] == 1);
  CHECK_NEAR(out[1], 0.25, 1e-15);
  CHECK_NEAR(out[2], -0.3, 1e-15);
  datamunge_free(out);
  CHECK_OK(datamunge_stats_pacf(s, 4, 2, &out));
  CHECK_NEAR(out[0], 0.25, 1e-15);
  CHECK_NEAR(out[1], (-0.3 - 0.0625) / (1 - 0.0625), 1e-15);
  datamunge_free(out);
  CHECK_OK(datamunge_stats_yule_walker(s, 4, 1, &out));
  CHECK_NEAR(out[0], 0.25, 1e-15);
  datamunge_free(out);
  const double c[] = {3, 3, 3};
  CHECK_STATUS(datamunge_stats_acf(c, 3, 1, &out), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "acf: series is constant");
  CHECK_STATUS(datamunge_stats_acf(s, 4, 4, &out), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "acf: need max_lag < length of series");
  CHECK_STATUS(datamunge_stats_pacf(s, 4, 0, &out), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "pacf: max_lag must be at least 1");

  /* CCF of a series with itself is symmetric with 1 at lag 0. */
  CHECK_OK(datamunge_stats_ccf(s, s, 4, 4, 1, &out));
  CHECK_NEAR(out[1], 1.0, 1e-15);
  CHECK_NEAR(out[0], 0.25, 1e-15);
  CHECK_NEAR(out[2], 0.25, 1e-15);
  datamunge_free(out);
  CHECK_STATUS(datamunge_stats_ccf(s, s, 4, 3, 1, &out), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "ccf: series must have the same length");

  /* AR(1) with phi = 0.5: rho_k = 0.5^k. */
  const double ar[] = {0.5};
  CHECK_OK(datamunge_stats_arma_acf(ar, 1, NULL, 0, 3, &out));
  CHECK(out[0] == 1);
  CHECK_NEAR(out[1], 0.5, 1e-12);
  CHECK_NEAR(out[3], 0.125, 1e-12);
  datamunge_free(out);
  /* MA(1) with theta = 0.5: rho_1 = 0.5 / 1.25, rho_2 = 0. */
  const double ma[] = {0.5};
  CHECK_OK(datamunge_stats_arma_acf(NULL, 0, ma, 1, 2, &out));
  CHECK_NEAR(out[1], 0.4, 1e-15);
  CHECK(out[2] == 0);
  datamunge_free(out);
  const double explosive[] = {1.5};
  CHECK_STATUS(datamunge_stats_arma_acf(explosive, 1, NULL, 0, 2, &out), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "arma_acf: psi-weights do not die out; AR part not stationary");

  datamunge_stats_HypothesisTestResult t;
  CHECK_OK(datamunge_stats_ljung_box_test(s, 4, 2, 0, &t));
  CHECK_NEAR(t.statistic, 4 * 6 * (0.0625 / 3 + 0.09 / 2), 1e-13);
  CHECK(t.parameter1 == 2 && t.p_value > 0 && t.p_value < 1 && t.method == NULL);
  CHECK_NEAR(t.p_value, exp(-t.statistic / 2), 1e-15); /* chi-square(2) survival */
  datamunge_stats_HypothesisTestResult_clear(&t);
  CHECK_STATUS(datamunge_stats_ljung_box_test(s, 4, 2, 2, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "ljung_box_test: lag must exceed fitdf");

  int calls = 0;
  size_t rows = 0;
  CHECK_OK(datamunge_stats_rolling_origin_errors(x, 5, naive, &calls, 2, 2, 1, &out, &rows));
  CHECK(rows == 3 && calls == 3);
  CHECK(out[0] == 5 && out[1] == 12); /* origin 2: last 4, errors 9-4, 16-4 */
  CHECK(out[4] == 9 && isnan(out[5])); /* origin 4: 25-16, past the end */
  datamunge_free(out);
  CHECK_STATUS(datamunge_stats_rolling_origin_errors(x, 5, failing, NULL, 2, 2, 1, &out, &rows),
               DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "forecaster failed");
  CHECK(out == NULL && rows == 0);
  CHECK_STATUS(datamunge_stats_rolling_origin_errors(x, 5, NULL, NULL, 2, 2, 1, &out, &rows),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "rolling_origin_errors: empty forecaster");
  CHECK_STATUS(datamunge_stats_rolling_origin_errors(x, 5, naive, &calls, 5, 2, 1, &out, &rows),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "rolling_origin_errors: need 1 <= initial < length");
  return check_finish();
}
