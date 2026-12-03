/* C tests for stats/circular (moments, summary, intervals, sampling, tests and von Mises fitting). */
#include <datamunge/stats/circular.h>

#include "../check.h"

#include <math.h>

static datamunge_status uniform_cdf(double x, double* out, void* user) {
  (void)user;
  *out = x / (2 * 3.141592653589793);
  return DATAMUNGE_OK;
}

static datamunge_status bad_cdf(double x, double* out, void* user) {
  (void)user;
  *out = x;
  return DATAMUNGE_OK;
}

int main(void) {
  const double                        pi = 3.141592653589793, a[4] = {0.1, -0.1, 0.2, -0.2};
  datamunge_stats_TrigonometricMoment m;
  datamunge_stats_CircularSummary     s;
  datamunge_stats_CircularTest        t;
  datamunge_stats_CircularTestOptions to = datamunge_stats_CircularTestOptions_default();
  datamunge_stats_VonMisesFitOptions  fo = datamunge_stats_VonMisesFitOptions_default();
  datamunge_stats_VonMisesFit         f;
  double                              iv[2], x = 0, sample[400];
  size_t                              i;

  CHECK(to.simulations == 0 && to.seed == 1 && isnan(fo.mean_direction) && fo.exact_inverse == 1);
  /* Symmetric about zero: direction 0, R = mean of cosines. */
  CHECK_OK(datamunge_stats_trigonometric_moment(a, 4, 1, &m));
  CHECK_NEAR(m.direction, 0.0, 1e-15);
  CHECK_NEAR(m.resultant_length, (cos(0.1) + cos(0.2)) / 2, 1e-15);
  CHECK_STATUS(datamunge_stats_trigonometric_moment(a, 4, 0, &m), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "trigonometric_moment: order must be at least 1");
  CHECK_STATUS(datamunge_stats_trigonometric_moment(a, 0, 1, &m), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "trigonometric_moment: need a nonempty sample of finite angles");

  CHECK_OK(datamunge_stats_circular_summary(a, 4, 0.95, &s));
  CHECK(s.n == 4 && s.lower < 0 && s.upper > 0);
  CHECK_NEAR(s.circular_variance, 1 - s.resultant_length, 1e-15);
  {
    const double opposite[2] = {0, pi};
    CHECK_OK(datamunge_stats_circular_summary(opposite, 2, 0.95, &s));
    CHECK(isnan(s.mean_direction) && isnan(s.upper));
    CHECK_STATUS(datamunge_stats_circular_mean_bootstrap_interval(opposite, 2, 0.95, 200, 1, iv),
                 DATAMUNGE_INVALID_ARGUMENT);
    CHECK_STR(datamunge_last_error(), "circular_mean_bootstrap_interval: the mean resultant is zero");
  }
  CHECK_OK(datamunge_stats_circular_mean_bootstrap_interval(a, 4, 0.9, 500, 7, iv));
  CHECK(iv[0] < 0 && iv[1] > 0 && iv[0] >= -0.2 && iv[1] <= 0.2);

  /* A concentrated von Mises sample: same seed, same draws; fit recovers mu and kappa. */
  CHECK_OK(datamunge_stats_von_mises_sample(400, 1.0, 8.0, 3, sample));
  CHECK_OK(datamunge_stats_von_mises_sample(1, 1.0, 8.0, 3, &x));
  CHECK(x == sample[0]);
  for (i = 0; i < 400; ++i)
    if (!(sample[i] > -pi && sample[i] <= pi)) break;
  CHECK(i == 400);
  CHECK_OK(datamunge_stats_von_mises_fit(sample, 400, &fo, &f));
  CHECK(fabs(f.mean_direction - 1.0) < 0.05 && f.concentration > 6.5 && f.concentration < 9.5);
  CHECK(f.concentration_lower < f.concentration && f.concentration < f.concentration_upper);
  CHECK(f.mean_lower < f.mean_direction && !f.boundary && !f.vanishing_resultant);
  CHECK_STATUS(datamunge_stats_von_mises_sample(3, 0, -1, 3, sample), DATAMUNGE_INVALID_ARGUMENT);

  /* Tests: the concentrated sample rejects uniformity; Monte Carlo p-values are (1 + 0) / 51. */
  to.simulations = 50;
  CHECK_OK(datamunge_stats_rayleigh_test(sample, 400, &to, &t));
  CHECK(t.p_value < 1e-10 && t.monte_carlo_p_value == 1.0 / 51.0);
  CHECK_OK(datamunge_stats_rayleigh_test_direction(sample, 400, 1.0, &to, &t));
  CHECK(t.p_value < 1e-10 && t.statistic > 0.9);
  CHECK_OK(datamunge_stats_kuiper_test(sample, 400, uniform_cdf, NULL, &to, &t));
  CHECK(t.p_value < 1e-10);
  CHECK_OK(datamunge_stats_kuiper_test(sample, 400, NULL, NULL, &to, &t));
  CHECK(t.p_value < 1e-10);
  CHECK_STATUS(datamunge_stats_kuiper_test(sample, 400, bad_cdf, NULL, &to, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "kuiper_test: the CDF must return values in [0, 1]");

  /* Bessel ratio helpers: A1(0) = 0, A1(inf) = 1, A1 and its inverse round-trip. */
  CHECK_OK(datamunge_stats_von_mises_a1(0, &x));
  CHECK(x == 0);
  CHECK_OK(datamunge_stats_von_mises_a1(2.0, &x));
  CHECK_NEAR(x, 0.6977746579640081, 1e-14); /* I1(2) / I0(2) */
  CHECK_OK(datamunge_stats_von_mises_a1_inverse(x, &x));
  CHECK_NEAR(x, 2.0, 1e-12);
  CHECK_OK(datamunge_stats_von_mises_a1_inverse(1.0, &x));
  CHECK(isinf(x));
  CHECK_OK(datamunge_stats_von_mises_cdf(pi, 0, 2.0, &x));
  CHECK_NEAR(x, 0.5, 1e-14);
  CHECK_OK(datamunge_stats_von_mises_log_likelihood(a, 4, 0, 0, &x));
  CHECK_NEAR(x, -4 * log(2 * pi), 1e-13);
  return check_finish();
}
