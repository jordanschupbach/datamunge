/* C tests for datamunge/stats/lomb_scargle.h. */
#include <datamunge/stats/lomb_scargle.h>
#include <datamunge/base/alloc.h>

#include "../check.h"

int main(void) {
  /* A pure sinusoid at f = 0.25 sampled irregularly: the peak is there and power ~ 1. */
  double t[60], y[60];
  for (int i = 0; i < 60; ++i) {
    t[i] = i * 0.7 + 0.3 * sin(i * 1.3);
    y[i] = 2.0 + 1.5 * sin(2 * 3.141592653589793 * 0.25 * t[i] + 0.4);
  }
  datamunge_stats_LombScargleOptions o = datamunge_stats_lomb_scargle_options_default();
  CHECK(o.fit_mean && o.center_data && o.samples_per_peak == 5 && o.method == DATAMUNGE_STATS_FALSE_ALARM_BALUEV);
  datamunge_stats_LombScargleResult r;
  CHECK_OK(datamunge_stats_lomb_scargle(t, 60, y, 60, NULL, 0, &o, &r));
  CHECK(r.count > 10);
  CHECK_NEAR(r.best_frequency, 0.25, 0.01);
  CHECK(r.best_power > 0.95 && r.best_power <= 1.0);
  CHECK(r.false_alarm_probability < 1e-10);
  CHECK_NEAR(r.offset, 2.0, 0.05);
  CHECK_NEAR(r.amplitude, 1.5, 0.05);
  datamunge_stats_LombScargleResult_free(&r);

  /* The grid: f_k = f_min + k df with df = 1 / (T spp). */
  double* f = NULL;
  size_t nf = 0;
  CHECK_OK(datamunge_stats_lomb_scargle_frequencies(t, 60, &o, &f, &nf));
  CHECK(nf > 2);
  CHECK_NEAR(f[1] - f[0], 2 * f[0], 1e-15);
  datamunge_free(f);

  double p[2];
  const double freqs[] = {0.25, 0.1};
  CHECK_OK(datamunge_stats_lomb_scargle_power(t, 60, y, 60, NULL, 0, freqs, 2, &o, p));
  CHECK(p[0] > 0.95 && p[1] < p[0]);
  double fit[2];
  const double tf[] = {0.0, 1.0};
  CHECK_OK(datamunge_stats_lomb_scargle_model(t, 60, y, 60, NULL, 0, 0.25, tf, 2, &o, fit));
  CHECK_NEAR(fit[0], 2.0 + 1.5 * sin(0.4), 1e-9);

  /* False-alarm level inverts the probability. */
  double level = 0, prob = 0;
  CHECK_OK(datamunge_stats_lomb_scargle_false_alarm_level(0.01, t, 60, y, 60, NULL, 0, &o, &level));
  CHECK_OK(datamunge_stats_lomb_scargle_false_alarm_probability(level, t, 60, y, 60, NULL, 0, &o, &prob));
  CHECK_NEAR(prob, 0.01, 1e-9);
  o.method = DATAMUNGE_STATS_FALSE_ALARM_SINGLE;
  CHECK_OK(datamunge_stats_lomb_scargle_false_alarm_probability(0.5, t, 60, y, 60, NULL, 0, &o, &prob));
  CHECK_NEAR(prob, pow(0.5, 28.5), 1e-20);

  /* Errors. */
  CHECK_STATUS(datamunge_stats_lomb_scargle_power(t, 60, y, 59, NULL, 0, freqs, 2, &o, p), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "lomb_scargle: t, y and dy must have equal lengths");
  CHECK_STATUS(datamunge_stats_lomb_scargle_power(t, 2, y, 2, NULL, 0, freqs, 2, &o, p), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "lomb_scargle: need at least three observations");
  const double bad[] = {0.0};
  CHECK_STATUS(datamunge_stats_lomb_scargle_power(t, 60, y, 60, NULL, 0, bad, 1, &o, p), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "lomb_scargle_power: frequencies must be positive and finite");
  CHECK_STATUS(datamunge_stats_lomb_scargle_false_alarm_level(1.0, t, 60, y, 60, NULL, 0, &o, &level),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "lomb_scargle_false_alarm_level: probability must be in (0, 1)");
  o.fit_mean = 0;
  o.center_data = 0;
  CHECK_STATUS(datamunge_stats_lomb_scargle_false_alarm_probability(0.5, t, 60, y, 60, NULL, 0, &o, &prob),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "lomb_scargle_false_alarm_probability: data must be centered or the mean fitted");
  o = datamunge_stats_lomb_scargle_options_default();
  o.samples_per_peak = 0;
  CHECK_STATUS(datamunge_stats_lomb_scargle_frequencies(t, 60, &o, &f, &nf), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "lomb_scargle: samples per peak and Nyquist factor must be positive");
  return check_finish();
}
