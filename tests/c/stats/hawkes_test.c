/* C tests for datamunge/stats/hawkes.h. */
#include <datamunge/base/alloc.h>
#include <datamunge/stats/hawkes.h>

#include <math.h>

#include "../check.h"

int main(void) {
  const datamunge_stats_HawkesParameters truth = {0.5, 0.6, 1.5};
  double* t = NULL;
  size_t n = 0;
  CHECK_OK(datamunge_stats_hawkes_simulate(&truth, 2000, 7, &t, &n));
  CHECK(n > 1000 && n < 4000 && t[0] > 0 && t[n - 1] <= 2000);
  for (size_t i = 1; i < n; ++i)
    if (!(t[i] > t[i - 1])) CHECK(0);
  double ll = 0, ll2 = 0;
  CHECK_OK(datamunge_stats_hawkes_log_likelihood(t, n, &truth, 2000, &ll));
  CHECK(isfinite(ll));
  datamunge_stats_HawkesParameters other = {1, 0.1, 1};
  CHECK_OK(datamunge_stats_hawkes_log_likelihood(t, n, &other, 2000, &ll2));
  CHECK(ll > ll2);

  const datamunge_stats_HawkesFitOptions o = {2000, 200};
  datamunge_stats_HawkesFit f;
  CHECK_OK(datamunge_stats_hawkes_fit(t, n, &o, &f));
  CHECK_NEAR(f.parameters.mu, 0.5, 0.15);
  CHECK_NEAR(f.branching_ratio, 0.4, 0.1);
  CHECK(f.log_likelihood >= ll && f.aic == -2 * f.log_likelihood + 6 && f.standard_errors[0] > 0);

  double* r = datamunge_alloc(n * sizeof *r);
  CHECK_OK(datamunge_stats_hawkes_residuals(t, n, &truth, r));
  double mean = 0;
  for (size_t i = 0; i < n; ++i) mean += r[i] / (double)n;
  CHECK_NEAR(mean, 1, 0.1);
  datamunge_free(r);
  datamunge_free(t);

  /* One event at 1 on [0, 2]: log(mu) - 2 mu - (alpha / beta)(1 - exp(-beta)). */
  const double one[1] = {1};
  CHECK_OK(datamunge_stats_hawkes_log_likelihood(one, 1, &truth, 2, &ll));
  CHECK_NEAR(ll, log(0.5) - 1 - 0.4 * (1 - exp(-1.5)), 1e-12);

  const double bad[2] = {2, 1};
  CHECK_STATUS(datamunge_stats_hawkes_log_likelihood(bad, 2, &truth, NAN, &ll), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "hawkes: times must be positive, finite and strictly increasing");
  CHECK_STATUS(datamunge_stats_hawkes_log_likelihood(one, 1, &truth, 0.5, &ll), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_stats_hawkes_fit(one, 1, &o, &f), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "hawkes_fit: need at least three events");
  const datamunge_stats_HawkesParameters zero = {0, 1, 1};
  CHECK_STATUS(datamunge_stats_hawkes_simulate(&zero, 1, 1, &t, &n), DATAMUNGE_INVALID_ARGUMENT);
  CHECK(t == NULL && n == 0);
  CHECK_STATUS(datamunge_stats_hawkes_simulate(&truth, INFINITY, 1, &t, &n), DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
