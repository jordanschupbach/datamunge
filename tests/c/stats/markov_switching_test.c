/* C tests for datamunge/stats/markov_switching.h. */
#include <datamunge/stats/markov_switching.h>

#include <math.h>

#include "../check.h"

int main(void) {
  /* Two well-separated persistent regimes: means -2 and 3. */
  enum { N = 60 };
  double y[N];
  for (int t = 0; t < N; ++t) {
    const int high = (t / 15) % 2;
    y[t] = (high ? 3.0 : -2.0) + 0.3 * sin(1.7 * t);
  }
  const datamunge_stats_MarkovSwitchingOptions opt = {2, true, true, 200, 500};
  datamunge_stats_MarkovSwitchingFit fit;
  CHECK_OK(datamunge_stats_fit_markov_switching(y, N, datamunge_cmat_f64_of(NULL, N, 0), &opt, &fit));
  CHECK(fit.n == N && fit.regimes == 2 && fit.regressors == 1 && fit.parameter_count == 6);
  const double lo = fit.coefficients[0] < fit.coefficients[1] ? fit.coefficients[0] : fit.coefficients[1];
  const double hi = fit.coefficients[0] < fit.coefficients[1] ? fit.coefficients[1] : fit.coefficients[0];
  CHECK_NEAR(lo, -2.0, 0.1);
  CHECK_NEAR(hi, 3.0, 0.1);
  /* Rows of the transition matrix sum to one; regimes are persistent. */
  CHECK_NEAR(fit.transition[0] + fit.transition[1], 1.0, 1e-12);
  CHECK(fit.transition[0] > 0.8 && fit.transition[3] > 0.8);
  CHECK_NEAR(fit.steady_state[0] + fit.steady_state[1], 1.0, 1e-9);
  CHECK(fit.expected_durations[0] > 5);
  CHECK_NEAR(fit.aic, -2 * fit.log_likelihood + 12, 1e-9);
  CHECK_NEAR(fit.smoothed_probabilities[0] + fit.smoothed_probabilities[1], 1.0, 1e-9);
  datamunge_stats_MarkovSwitchingFit_clear(&fit);
  CHECK(fit.parameters == NULL);

  datamunge_stats_MarkovSwitchingOptions bad = opt;
  bad.regimes = 1;
  CHECK_STATUS(datamunge_stats_fit_markov_switching(y, N, datamunge_cmat_f64_of(NULL, N, 0), &bad, &fit),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "fit_markov_switching: need at least two regimes");
  CHECK_STATUS(datamunge_stats_fit_markov_switching(y, 8, datamunge_cmat_f64_of(NULL, 8, 0), &opt, &fit),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "fit_markov_switching: too few observations for the parameters");
  CHECK_STATUS(datamunge_stats_fit_markov_switching(y, N, datamunge_cmat_f64_of(NULL, N - 1, 0), &opt, &fit),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "fit_markov_switching: x must have one row per observation");
  double flat[N];
  for (int t = 0; t < N; ++t) flat[t] = 1;
  CHECK_STATUS(datamunge_stats_fit_markov_switching(flat, N, datamunge_cmat_f64_of(NULL, N, 0), &opt, &fit),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "fit_markov_switching: the regression fits exactly");
  return check_finish();
}
