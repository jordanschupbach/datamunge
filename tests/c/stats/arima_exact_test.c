/** @file arima_exact_test.c
 *  @brief C tests for stats/arima_exact.h (closed-form white-noise and AR(1) likelihoods, the diffuse
 *         random walk, fits, forecasts and error messages). */
#include "../check.h"

#include <datamunge/base/alloc.h>
#include <datamunge/stats/arima_exact.h>

#include <math.h>
#include <string.h>

static const double pi = 3.141592653589793238462643383279502884;

int main(void) {
  const double                      y4[4] = {1, -1, 2, -2};
  double                            res[200], y[200], fm[3], fse[3], prev;
  datamunge_stats_ArimaOrder        o;
  datamunge_stats_ArimaCoefficients c;
  datamunge_stats_ArimaLikelihood   l;
  datamunge_stats_ExactArimaOptions opt;
  datamunge_stats_ExactArimaFit     fit;
  datamunge_stats_ExactArimaState   st;
  double                            phi = 0.5, sum;
  size_t                            t;

  /* White noise: F_t = 1 and v_t = y_t, so sigma2 = mean of squares. */
  memset(&o, 0, sizeof o);
  memset(&c, 0, sizeof c);
  CHECK_OK(datamunge_stats_arima_likelihood(y4, 4, &o, &c, 0.0, &l, res));
  CHECK(l.observations_used == 4);
  CHECK_NEAR(l.sigma2, 2.5, 1e-15);
  CHECK_NEAR(l.log_likelihood, -2.0 * (log(2 * pi * 2.5) + 1), 1e-12);
  for (t = 0; t < 4; ++t) CHECK(res[t] == y4[t]);

  /* A mean is subtracted first; NaN is skipped and leaves a NaN residual. */
  {
    const double ym[3] = {2, NAN, 4};
    CHECK_OK(datamunge_stats_arima_likelihood(ym, 3, &o, &c, 3.0, &l, res));
    CHECK(l.observations_used == 2 && res[0] == -1 && isnan(res[1]) && res[2] == 1);
    CHECK_NEAR(l.sigma2, 1.0, 1e-15);
  }

  /* AR(1): F_1 = 1 / (1 - phi^2), then one-step residuals y_t - phi y_{t-1}. */
  o.p       = 1;
  c.ar      = &phi;
  c.ar_size = 1;
  CHECK_OK(datamunge_stats_arima_likelihood(y4, 4, &o, &c, 0.0, &l, res));
  CHECK_NEAR(res[0], 1.0 * sqrt(1 - phi * phi), 1e-12);
  CHECK_NEAR(res[1], -1 - phi * 1, 1e-12);
  CHECK_NEAR(res[3], -2 - phi * 2, 1e-12);
  sum = (1 - phi * phi) + 1.5 * 1.5 + 2.5 * 2.5 + 3.0 * 3.0;
  CHECK_NEAR(l.sigma2, sum / 4, 1e-12);
  CHECK_NEAR(l.log_likelihood, -2.0 * (log(2 * pi * sum / 4) + 1) - 0.5 * log(1 / (1 - phi * phi)), 1e-12);

  /* Random walk: the first observation is diffuse and leaves the likelihood. */
  memset(&o, 0, sizeof o);
  memset(&c, 0, sizeof c);
  o.d = 1;
  CHECK_OK(datamunge_stats_arima_likelihood(y4, 4, &o, &c, 0.0, &l, res));
  CHECK(l.observations_used == 3);
  CHECK_NEAR(res[1], -2.0, 1e-5);
  CHECK_NEAR(l.sigma2, (4.0 + 9.0 + 16.0) / 3, 1e-4);

  /* Errors. */
  o.seasonal_d = 1;
  CHECK_STATUS(datamunge_stats_arima_likelihood(y4, 4, &o, &c, 0.0, &l, res), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "arima: seasonal terms need a period of at least 2");
  memset(&o, 0, sizeof o);
  o.q = 1;
  CHECK_STATUS(datamunge_stats_arima_likelihood(y4, 4, &o, &c, 0.0, &l, res), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "arima: coefficient lengths must match the orders");
  o.q       = 0;
  o.p       = 1;
  phi       = INFINITY;
  c.ar      = &phi;
  c.ar_size = 1;
  CHECK_STATUS(datamunge_stats_arima_likelihood(y4, 4, &o, &c, 0.0, &l, res), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "arima: coefficients must be finite");
  phi = 1.0;
  CHECK_STATUS(datamunge_stats_arima_likelihood(y4, 4, &o, &c, 0.0, &l, res), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "arima: non-stationary AR part");
  phi = 0.5;
  CHECK_STATUS(datamunge_stats_arima_likelihood(y4, 4, &o, &c, NAN, &l, res), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "arima_likelihood: values must be finite or NaN, and the mean finite");
  CHECK_STATUS(datamunge_stats_arima_likelihood(NULL, 0, &o, &c, 0.0, &l, NULL), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "arima_likelihood: too few observations");

  /* Fit with only a mean: the estimate is the sample mean and the forecast is flat. */
  opt = datamunge_stats_ExactArimaOptions_default();
  CHECK(opt.include_mean == 1 && opt.max_iterations == 500 && opt.regressor_name_count == 0);
  sum = 0;
  for (t = 0; t < 40; ++t) {
    y[t] = 3.0 + sin(37.0 * (double)t);
    sum += y[t];
  }
  CHECK_OK(datamunge_stats_fit_arima_exact(y, 40, &opt, &fit));
  CHECK(fit.estimate_count == 1 && fit.name_sizes[0] == 9 && strcmp(fit.names[0], "intercept") == 0);
  CHECK_NEAR(fit.mean, sum / 40, 1e-6);
  CHECK(fit.estimates[0] == fit.mean && fit.observations_used == 40 && fit.residual_count == 40);
  CHECK(fit.standard_errors[0] > 0);
  CHECK_NEAR(fit.aic, -2 * fit.log_likelihood + 4, 1e-12);
  st = datamunge_stats_ExactArimaFit_state(&fit);
  CHECK_OK(datamunge_stats_forecast_arima_exact(&st, 3, datamunge_cmat_f64_of(NULL, 0, 0), fm, fse));
  for (t = 0; t < 3; ++t) {
    CHECK(fm[t] == fit.mean);
    CHECK_NEAR(fse[t], sqrt(fit.sigma2), 1e-12);
  }
  st.final_state_size = 0;
  CHECK_STATUS(datamunge_stats_forecast_arima_exact(&st, 3, datamunge_cmat_f64_of(NULL, 0, 0), fm, fse),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "forecast_arima_exact: fit has no filter state");
  datamunge_stats_ExactArimaFit_clear(&fit);
  CHECK(fit.estimates == NULL && fit.estimate_count == 0);
  datamunge_stats_ExactArimaFit_clear(NULL);

  /* AR(1) fit of the header example, with a regressor name and forecasts that decay at the AR rate. */
  prev = 0;
  y[0] = 0;
  for (t = 1; t < 200; ++t) y[t] = prev = .7 * prev + sin(37.0 * (double)t);
  opt.order.p      = 1;
  opt.include_mean = 0;
  CHECK_OK(datamunge_stats_fit_arima_exact(y, 200, &opt, &fit));
  CHECK_NEAR(fit.ar[0], 0.764, 5e-4);
  CHECK(strcmp(fit.names[0], "ar1") == 0 && fit.state_size == 1 && fit.converged);
  st = datamunge_stats_ExactArimaFit_state(&fit);
  CHECK_OK(datamunge_stats_forecast_arima_exact(&st, 2, datamunge_cmat_f64_of(NULL, 0, 0), fm, fse));
  CHECK_NEAR(fm[1] / fm[0], fit.ar[0], 1e-12);
  CHECK_NEAR(fse[0], 0.701, 5e-4);
  datamunge_stats_ExactArimaFit_clear(&fit);

  /* Regressors: named columns, shape checks. */
  {
    double         x[60];
    datamunge_text name = datamunge_text_of("trend");
    opt              = datamunge_stats_ExactArimaOptions_default();
    for (t = 0; t < 60; ++t) {
      x[t] = (double)t;
      y[t] = 1 + 0.5 * (double)t + sin(37.0 * (double)t);
    }
    opt.regressors           = datamunge_cmat_f64_of(x, 60, 1);
    opt.regressor_names      = &name;
    opt.regressor_name_count = 1;
    CHECK_OK(datamunge_stats_fit_arima_exact(y, 60, &opt, &fit));
    CHECK(fit.estimate_count == 2 && strcmp(fit.names[1], "trend") == 0 && fit.regression_size == 1);
    CHECK_NEAR(fit.regression[0], 0.5, 0.02);
    st = datamunge_stats_ExactArimaFit_state(&fit);
    CHECK_STATUS(datamunge_stats_forecast_arima_exact(&st, 2, datamunge_cmat_f64_of(x, 1, 1), fm, fse),
                 DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "forecast_arima_exact: need horizon rows of future regressors, one column each");
    {
      const double fx[2] = {60, 61};
      CHECK_OK(datamunge_stats_forecast_arima_exact(&st, 2, datamunge_cmat_f64_of(fx, 2, 1), fm, fse));
      CHECK_NEAR(fm[1] - fm[0], fit.regression[0], 1e-12);
    }
    datamunge_stats_ExactArimaFit_clear(&fit);

    CHECK_STATUS(datamunge_stats_fit_arima_exact(y, 59, &opt, &fit), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "fit_arima_exact: regressors need one row per observation");
    opt.regressor_name_count = 2;
    CHECK_STATUS(datamunge_stats_fit_arima_exact(y, 60, &opt, &fit), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "fit_arima_exact: need one name per regressor");
    opt.regressor_name_count = 0;
    x[3]                     = NAN;
    CHECK_STATUS(datamunge_stats_fit_arima_exact(y, 60, &opt, &fit), DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "fit_arima_exact: regressors must be finite");
    CHECK(fit.estimates == NULL);
  }
  opt     = datamunge_stats_ExactArimaOptions_default();
  y[2]    = INFINITY;
  CHECK_STATUS(datamunge_stats_fit_arima_exact(y, 10, &opt, &fit), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "fit_arima_exact: values must be finite or NaN");
  opt.order.p = 3;
  CHECK_STATUS(datamunge_stats_fit_arima_exact(y, 2, &opt, &fit), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "fit_arima_exact: too few observations for the model");
  opt.order.seasonal_q = 1;
  CHECK_STATUS(datamunge_stats_fit_arima_exact(y, 2, &opt, &fit), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "arima: seasonal terms need a period of at least 2");
  return check_finish();
}
