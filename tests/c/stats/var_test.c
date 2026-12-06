/** @file var_test.c
 *  @brief Native checks for fitting, order selection, causality and VAR responses.
 */
#include "../check.h"

#include <datamunge/stats/var.h>

/** @brief Constructs a deterministic bivariate series with cross-variable signal. */
static void simulate(double* y, size_t count) {
  uint64_t state = 12345;
  y[0] = y[1] = 0;
  for (size_t t = 1; t < count; ++t) {
    state = state * UINT64_C(6364136223846793005) + UINT64_C(1442695040888963407);
    const double e0 = (double)(state >> 11) / 9007199254740992.0 - .5;
    state = state * UINT64_C(6364136223846793005) + UINT64_C(1442695040888963407);
    const double e1 = .6 * e0 + (double)(state >> 11) / 9007199254740992.0 - .5;
    y[2 * t] = .5 * y[2 * t - 2] + .1 * y[2 * t - 1] + e0;
    y[2 * t + 1] = .4 * y[2 * t - 2] + .3 * y[2 * t - 1] + e1;
  }
}

/** @brief Checks a strided fit and the fitted-model diagnostics. */
static void fit_and_diagnostics(void) {
  double y[800];
  simulate(y, 400);
  const datamunge_cmat_f64 swapped = {y + 1, 400, 2, 2, -1};
  datamunge_stats_VarModel fit = {0};
  CHECK_OK(datamunge_stats_fit_var(swapped, (datamunge_stats_VarOptions){1, DATAMUNGE_STATS_VAR_CONSTANT}, &fit));
  if (!fit.view.parameters.data) return;
  CHECK(fit.view.observations == 399 && fit.view.variables == 2 && fit.view.lag_count == 1);
  CHECK(fit.stable && fit.companion_moduli.size == 2);
  CHECK(fit.residuals.rows == 399 && fit.standard_errors.rows == 3);
  CHECK_NEAR(fit.view.lag_matrices[0].data[1], .4, .13);
  CHECK_NEAR(fit.view.sigma.data[0] * 396 / 399, fit.sigma_mle.data[0], 1e-14);
  CHECK(fit.view.history.data[0] == y[799] && fit.view.history.data[1] == y[798]);

  const size_t caused[] = {0}, causing[] = {1};
  datamunge_stats_GrangerTest f = {0}, w = {0};
  CHECK_OK(datamunge_stats_granger_causality(&fit.view, datamunge_cvec_sz_of(caused, 1),
      datamunge_cvec_sz_of(causing, 1), DATAMUNGE_STATS_GRANGER_F, &f));
  CHECK_OK(datamunge_stats_granger_causality(&fit.view, datamunge_cvec_sz_of(caused, 1),
      datamunge_cvec_sz_of(causing, 1), DATAMUNGE_STATS_GRANGER_WALD, &w));
  CHECK(f.restrictions == 1 && f.denominator_df == 792);
  CHECK(w.statistic == f.statistic && f.p_value < .01 && w.p_value < .01);

  datamunge_stats_VarImpulseResponse first = {0}, second = {0};
  const datamunge_stats_VarIrfOptions tuning = {false, 23, .9, 3};
  CHECK_OK(datamunge_stats_var_impulse_response(&fit.view, 2, tuning, &first));
  CHECK_OK(datamunge_stats_var_impulse_response(&fit.view, 2, tuning, &second));
  CHECK(first.responses.count == 3 && first.lower.count == 3 && first.upper.count == 3);
  if (first.responses.data && first.lower.data && first.upper.data && second.upper.data) {
    CHECK(first.responses.data[0] == 1 && first.responses.data[1] == 0);
    CHECK(first.lower.data[0] == 1 && first.upper.data[1] == 0);
    CHECK(memcmp(first.upper.data, second.upper.data, 12 * sizeof(double)) == 0);
  }
  datamunge_stats_VarImpulseResponse_clear(&first);
  datamunge_stats_VarImpulseResponse_clear(&second);
  datamunge_stats_VarModel_clear(&fit);
  CHECK(!fit.view.parameters.data && !fit.view.lag_count && !fit.companion_moduli.data);

  datamunge_stats_VarOrderSelection order = {0};
  CHECK_OK(datamunge_stats_select_var_order(swapped, 4, DATAMUNGE_STATS_VAR_CONSTANT, &order));
  CHECK(order.count == 5 && order.bic_order == 1);
  datamunge_stats_VarOrderSelection_clear(&order);
}

/** @brief Checks an independently specified AR(1) forecast and response sequence. */
static void forecast_and_impulse(void) {
  const double parameters[] = {2}, covariance[] = {4}, history[] = {6}, coefficient[] = {.5};
  const datamunge_cmat_f64 lags[] = {datamunge_cmat_f64_of(coefficient, 1, 1)};
  const datamunge_stats_VarModelView model = {
    .lags = 1, .variables = 1, .observations = 100, .trend = DATAMUNGE_STATS_VAR_CONSTANT,
    .parameters = datamunge_cmat_f64_of(parameters, 1, 1), .sigma = datamunge_cmat_f64_of(covariance, 1, 1),
    .history = datamunge_cmat_f64_of(history, 1, 1), .lag_matrices = lags, .lag_count = 1};
  datamunge_stats_VarForecast forecast = {0};
  CHECK_OK(datamunge_stats_forecast_var(&model, 3, &forecast));
  CHECK(forecast.mean.rows == 3 && forecast.covariance.count == 3);
  if (forecast.mean.data && forecast.covariance.data) {
    CHECK(forecast.mean.data[0] == 5 && forecast.mean.data[1] == 4.5 && forecast.mean.data[2] == 4.25);
    CHECK(forecast.covariance.data[0] == 4 && forecast.covariance.data[1] == 5 && forecast.covariance.data[2] == 5.25);
  }
  datamunge_stats_VarForecast_clear(&forecast);

  datamunge_stats_VarImpulseResponse impulse = {0};
  CHECK_OK(datamunge_stats_var_impulse_response(&model, 3, (datamunge_stats_VarIrfOptions){true, 0, .95, 1}, &impulse));
  CHECK(impulse.responses.count == 4 && impulse.lower.count == 0);
  if (impulse.responses.data)
    CHECK(impulse.responses.data[0] == 2 && impulse.responses.data[1] == 1 && impulse.responses.data[3] == .25);
  datamunge_stats_VarImpulseResponse_clear(&impulse);

  datamunge_stats_VarMatrices shares = {0};
  CHECK_OK(datamunge_stats_var_variance_decomposition(&model, 3, &shares));
  CHECK(shares.count == 3);
  if (shares.data) CHECK(shares.data[0] == 1 && shares.data[1] == 1 && shares.data[2] == 1);
  datamunge_stats_VarMatrices_clear(&shares);
}

/** @brief Checks invalid observation matrices, horizon and singular covariance. */
static void invalid_inputs(void) {
  const double y[] = {1, 1, 1, 1, 1, 1};
  datamunge_stats_VarModel fit = {0};
  CHECK_STATUS(datamunge_stats_fit_var(datamunge_cmat_f64_of(y, 6, 1),
      (datamunge_stats_VarOptions){1, DATAMUNGE_STATS_VAR_CONSTANT}, &fit), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "VAR: singular design or residual covariance");
  CHECK(!fit.view.parameters.data && !fit.view.lag_count);
  const double nonfinite[] = {0, NAN};
  CHECK_STATUS(datamunge_stats_fit_var(datamunge_cmat_f64_of(nonfinite, 2, 1),
      (datamunge_stats_VarOptions){1, DATAMUNGE_STATS_VAR_NONE}, &fit), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "fit_var: observations must be finite");

  const double sigma[] = {0};
  const datamunge_stats_VarModelView model = {.variables = 1, .sigma = datamunge_cmat_f64_of(sigma, 1, 1)};
  datamunge_stats_VarForecast forecast = {0};
  datamunge_stats_VarImpulseResponse impulse = {0};
  CHECK_STATUS(datamunge_stats_forecast_var(&model, 0, &forecast), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_stats_var_impulse_response(&model, 2,
      (datamunge_stats_VarIrfOptions){false, 0, .95, 0}, &impulse), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "var_impulse_response: residual covariance is not positive definite");
  CHECK(!impulse.responses.data && !impulse.lower.data);
}

int main(void) {
  fit_and_diagnostics();
  forecast_and_impulse();
  invalid_inputs();
  return check_finish();
}
