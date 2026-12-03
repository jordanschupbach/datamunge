/* C tests for datamunge/stats/zero_augmented_count.h. */
#include <datamunge/stats/zero_augmented_count.h>

#include <math.h>

#include "../check.h"

int main(void) {
  /* Intercept-only designs; counts with excess zeros. */
  enum { N = 20 };
  double ones[N];
  size_t y[N];
  const size_t pattern[10] = {0, 0, 0, 0, 1, 2, 3, 2, 1, 4};
  for (int i = 0; i < N; ++i) {
    ones[i] = 1;
    y[i] = pattern[i % 10];
  }
  const datamunge_cmat_f64 x = datamunge_cmat_f64_of(ones, N, 1);
  datamunge_stats_ZeroAugmentedCountOptions opt = {DATAMUNGE_STATS_ZERO_AUGMENTED_COUNT_POISSON, NULL, 0, NULL, 0,
                                                   400, 1e-9};
  datamunge_stats_ZeroAugmentedCountResult r;
  CHECK_OK(datamunge_stats_hurdle_count_regression(x, x, y, N, &opt, &r));
  /* Hurdle zero probability is the zero fraction 0.4 (logit), count part a truncated Poisson. */
  CHECK(r.model == DATAMUNGE_STATS_ZERO_AUGMENTED_COUNT_HURDLE);
  CHECK(r.count_coefficient_count == 1 && r.zero_coefficient_count == 1 && r.dispersion == 0);
  CHECK_NEAR(r.zero_coefficients[0], log(0.4 / 0.6), 1e-6);
  CHECK_NEAR(r.fitted.zero_probability[0], 0.4, 1e-7);
  /* Truncated mean equals the positive-count mean 13/6. */
  CHECK_NEAR(r.fitted.mean[0] / 0.6, 13.0 / 6.0, 1e-6);
  CHECK(r.status == DATAMUNGE_STATS_ZERO_AUGMENTED_COUNT_CONVERGED && r.covariance_size == 2);
  CHECK(r.covariance[0] > 0 && r.covariance[3] > 0);
  datamunge_stats_ZeroAugmentedCountPrediction pr;
  CHECK_OK(datamunge_stats_zero_augmented_count_predict(r.model, r.count_coefficients, 1, r.zero_coefficients, 1,
                                                        r.dispersion, datamunge_cmat_f64_of(ones, 2, 1),
                                                        datamunge_cmat_f64_of(ones, 2, 1), NULL, 0, &pr));
  CHECK(pr.n == 2 && pr.mean[1] == r.fitted.mean[0]);
  datamunge_stats_ZeroAugmentedCountPrediction_clear(&pr);
  CHECK_STATUS(datamunge_stats_zero_augmented_count_predict(7, r.count_coefficients, 1, r.zero_coefficients, 1,
                                                            r.dispersion, datamunge_cmat_f64_of(ones, 2, 1),
                                                            datamunge_cmat_f64_of(ones, 2, 1), NULL, 0, &pr),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "zero-augmented count: incompatible prediction inputs");
  datamunge_stats_ZeroAugmentedCountResult_clear(&r);
  CHECK(r.count_coefficients == NULL);

  /* Zero-inflated NB fit runs and reports a finite likelihood. */
  opt.family = DATAMUNGE_STATS_ZERO_AUGMENTED_COUNT_NEGATIVE_BINOMIAL;
  CHECK_OK(datamunge_stats_zero_inflated_count_regression(x, x, y, N, &opt, &r));
  CHECK(r.model == DATAMUNGE_STATS_ZERO_AUGMENTED_COUNT_ZERO_INFLATED && isfinite(r.log_likelihood));
  CHECK(r.fitted.n == N && r.fitted.zero_probability[0] > 0.39);
  datamunge_stats_ZeroAugmentedCountResult_clear(&r);

  /* Errors. */
  size_t zeros[N] = {0};
  CHECK_STATUS(datamunge_stats_hurdle_count_regression(x, x, zeros, N, &opt, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "zero-augmented count: invalid inputs or no observed positive counts");
  double two[2 * N];
  for (int i = 0; i < N; ++i) two[2 * i] = 1, two[2 * i + 1] = 2;
  CHECK_STATUS(datamunge_stats_hurdle_count_regression(datamunge_cmat_f64_of(two, N, 2), x, y, N, &opt, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "zero-augmented count: rank-deficient design");
  double zcol[N] = {0};
  CHECK_STATUS(datamunge_stats_hurdle_count_regression(x, datamunge_cmat_f64_of(zcol, N, 1), y, N, &opt, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "zero-augmented count: an active design column is zero");
  return check_finish();
}
