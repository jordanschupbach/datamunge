/* C tests for stats/bootstrap (summary intervals, resampling and bootstrap-t). */
#include <datamunge/stats/bootstrap.h>

#include "../check.h"

#include <math.h>

static datamunge_status mean_stat(const double* x, size_t n, double* out, void* user) {
  double s = 0;
  size_t i;
  (void)user;
  for (i = 0; i < n; ++i) s += x[i];
  *out = s / (double)n;
  return DATAMUNGE_OK;
}

static datamunge_status se_stat(const double* x, size_t n, double* out, void* user) {
  double m = 0, ss = 0;
  size_t i;
  (void)user;
  mean_stat(x, n, &m, NULL);
  for (i = 0; i < n; ++i) ss += (x[i] - m) * (x[i] - m);
  *out = n > 1 ? sqrt(ss / (double)(n - 1) / (double)n) : 0;
  return DATAMUNGE_OK;
}

static datamunge_status failing(const double* x, size_t n, double* out, void* user) {
  (void)x;
  (void)n;
  (void)out;
  (void)user;
  return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "statistic failed");
}

int main(void) {
  const double                               reps[5] = {5, 1, 4, 2, 3}, sample[8] = {1, 4, 2, 8, 5, 7, 3, 6};
  datamunge_stats_BootstrapOptions           o = datamunge_stats_BootstrapOptions_default();
  datamunge_stats_BootstrapResult            r, r2;
  datamunge_stats_StudentizedBootstrapResult t;
  datamunge_random_MersenneTwister64         engine;
  datamunge_random_Source                    source;

  CHECK(o.num_resamples == 2000 && o.confidence_level == 0.95 && o.seed == 42);
  CHECK_OK(datamunge_stats_BootstrapOptions_validate(&o));
  o.num_resamples = 0;
  CHECK_STATUS(datamunge_stats_BootstrapOptions_validate(&o), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Bootstrap: num_resamples must be >=1");
  o.num_resamples = 500;

  /* Replicates 1..5 around estimate 3: no bias, SE = sd(1..5), type-7 quantiles at 0.025/0.975. */
  CHECK_OK(datamunge_stats_bootstrap_summary(3.0, reps, 5, NULL, 0, 0.95, &r));
  CHECK(r.replicate_count == 5 && r.replicates[0] == 5.0);
  CHECK(r.bias == 0.0);
  CHECK_NEAR(r.standard_error, sqrt(2.5), 1e-15);
  CHECK_NEAR(r.percentile_interval[0], 1.1, 1e-14);
  CHECK_NEAR(r.percentile_interval[1], 4.9, 1e-14);
  CHECK_NEAR(r.basic_interval[0], 1.1, 1e-14);
  CHECK_NEAR(r.normal_interval[1], 3.0 + 1.959963984540054 * sqrt(2.5), 1e-12);
  CHECK(r.bca_interval[0] == r.percentile_interval[0]);
  datamunge_stats_BootstrapResult_free(&r);
  CHECK(r.replicates == NULL);
  CHECK_STATUS(datamunge_stats_bootstrap_summary(3.0, reps, 0, NULL, 0, 0.95, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Bootstrap: replicates must not be empty");
  CHECK_STATUS(datamunge_stats_bootstrap_summary(INFINITY, reps, 5, NULL, 0, 0.95, &r), DATAMUNGE_DOMAIN_ERROR);
  CHECK_STR(datamunge_last_error(), "Bootstrap: statistic must be finite");

  /* Resampling the mean: the interval brackets the sample mean 4.5; same seed, same result. */
  CHECK_OK(datamunge_stats_Bootstrap_run(&o, sample, 8, mean_stat, NULL, &r));
  CHECK(r.estimate == 4.5 && r.replicate_count == 500);
  CHECK(r.percentile_interval[0] < 4.5 && r.percentile_interval[1] > 4.5);
  CHECK(r.bca_interval[0] < 4.5 && r.bca_interval[1] > 4.5);
  CHECK(r.standard_error > 0.5 && r.standard_error < 1.0); /* sd 2.45 / sqrt(8) = 0.87 */
  datamunge_random_MersenneTwister64_seed(&engine, 42);
  source = datamunge_random_MersenneTwister64_source(&engine);
  CHECK_OK(datamunge_stats_Bootstrap_run_with_source(&o, sample, 8, mean_stat, NULL, &source, &r2));
  CHECK(r2.replicates[0] == r.replicates[0] && r2.replicates[499] == r.replicates[499]);
  datamunge_stats_BootstrapResult_free(&r);
  datamunge_stats_BootstrapResult_free(&r2);
  CHECK_STATUS(datamunge_stats_Bootstrap_run(&o, sample, 0, mean_stat, NULL, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Bootstrap::run: sample must not be empty");
  CHECK_STATUS(datamunge_stats_Bootstrap_run(&o, sample, 8, failing, NULL, &r), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "statistic failed");

  CHECK_OK(datamunge_stats_Bootstrap_run_studentized(&o, sample, 8, mean_stat, NULL, se_stat, NULL, &t));
  CHECK(t.estimate == 4.5 && t.pivot_count + t.discarded == 500);
  CHECK(t.interval[0] < 4.5 && t.interval[1] > 4.5);
  datamunge_stats_StudentizedBootstrapResult_free(&t);
  o.num_resamples = 1;
  CHECK_STATUS(datamunge_stats_Bootstrap_run_studentized(&o, sample, 8, mean_stat, NULL, se_stat, NULL, &t),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Bootstrap-t: need a nonempty sample and at least two resamples");
  return check_finish();
}
