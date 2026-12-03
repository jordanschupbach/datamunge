/* C tests for datamunge/stats/u_statistic.h. */
#include <datamunge/stats/u_statistic.h>

#include <math.h>

#include "../check.h"

static datamunge_status half_square(const double* x, size_t m, double* out, void* user) {
  (void)user;
  (void)m;
  *out = 0.5 * (x[0] - x[1]) * (x[0] - x[1]);
  return DATAMUNGE_OK;
}

static datamunge_status first(const double* x, size_t m, double* out, void* user) {
  (void)user;
  (void)m;
  *out = x[0];
  return DATAMUNGE_OK;
}

static datamunge_status not_finite(const double* x, size_t m, double* out, void* user) {
  (void)user;
  (void)m;
  (void)x;
  *out = INFINITY;
  return DATAMUNGE_OK;
}

int main(void) {
  datamunge_stats_UStatistic u;
  const datamunge_stats_UStatisticOptions complete = {0, 42};
  CHECK_STATUS(datamunge_stats_UStatistic_init(&u, 0, complete), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "UStatistic: degree must be >= 1");
  CHECK_OK(datamunge_stats_UStatistic_init(&u, 2, complete));

  /* Half-square kernel: U = sample variance of {1, 2, 4} = 7/3. */
  const double x[3] = {1, 2, 4};
  datamunge_stats_UStatisticAnalysis a;
  CHECK_OK(datamunge_stats_UStatistic_analyze(&u, x, 3, half_square, NULL, 1, &a));
  CHECK_NEAR(a.result.estimate, 7.0 / 3.0, 1e-14);
  CHECK(a.result.complete && a.result.num_terms == 3 && a.term_count == 3);
  CHECK(a.inclusions[0] == 2 && a.inclusions[1] == 2 && a.inclusions[2] == 2);
  /* Lexicographic pairs (0,1), (0,2), (1,2). */
  CHECK(a.term_indices[0] == 0 && a.term_indices[1] == 1 && a.term_indices[4] == 1 && a.term_indices[5] == 2);
  CHECK_NEAR(a.term_kernel[1], 4.5, 0);
  /* Pseudo-values average back to the estimate. */
  CHECK_NEAR((a.pseudo_value[0] + a.pseudo_value[1] + a.pseudo_value[2]) / 3, a.result.estimate, 1e-12);
  double summary[10];
  datamunge_stats_u_statistic_summary(&a.result, a.inclusions, a.n, a.kernel_variance, a.monte_carlo_variance,
                                      a.jackknife_variance, summary);
  CHECK(summary[0] == 3 && summary[1] == 2 && summary[2] == 3 && summary[3] == 1 && summary[4] == 3);
  CHECK(summary[8] == 0);
  datamunge_stats_UStatisticAnalysis_free(&a);
  CHECK(a.inclusions == NULL);

  /* Incomplete draws: B terms, Monte Carlo variance kernel_variance / B. */
  const datamunge_stats_UStatisticOptions draws = {50, 7};
  CHECK_OK(datamunge_stats_UStatistic_init(&u, 2, draws));
  CHECK_OK(datamunge_stats_UStatistic_analyze(&u, x, 3, half_square, NULL, 0, &a));
  CHECK(!a.result.complete && a.result.num_terms == 50 && a.term_count == 0);
  CHECK_NEAR(a.monte_carlo_variance, a.kernel_variance / 50, 1e-15);
  CHECK(isnan(a.jackknife_variance));
  datamunge_stats_UStatisticAnalysis_free(&a);

  /* Calibration path: one budget, columns in order. */
  double path[8];
  const size_t budgets[1] = {10};
  CHECK_OK(datamunge_stats_UStatistic_incomplete_path(&u, x, 3, half_square, NULL, budgets, 1, 20, path));
  CHECK(path[0] == 10 && path[1] == 20);
  CHECK_NEAR(path[2], 7.0 / 3.0, 1e-14);
  const size_t zero[1] = {0};
  CHECK_STATUS(datamunge_stats_UStatistic_incomplete_path(&u, x, 3, half_square, NULL, zero, 1, 20, path),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "UStatistic::incomplete_path: positive budgets and repetitions required");

  /* Errors. */
  CHECK_STATUS(datamunge_stats_UStatistic_analyze(&u, x, 1, half_square, NULL, 0, &a), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "UStatistic: degree must not exceed sample size");
  const double bad[2] = {1, NAN};
  CHECK_STATUS(datamunge_stats_UStatistic_analyze(&u, bad, 2, half_square, NULL, 0, &a), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "UStatistic: sample values must be finite");
  CHECK_STATUS(datamunge_stats_UStatistic_analyze(&u, x, 3, not_finite, NULL, 0, &a), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "UStatistic: kernel values must be finite");
  double ones[200];
  for (int i = 0; i < 200; ++i) ones[i] = 1;
  CHECK_OK(datamunge_stats_UStatistic_init(&u, 100, complete));
  CHECK_STATUS(datamunge_stats_UStatistic_analyze(&u, ones, 200, first, NULL, 0, &a), DATAMUNGE_OVERFLOW);

  /* Two-point law of the mean (degree 1): E = p high + (1 - p) low, Var = p (1 - p) (high - low)^2 / n. */
  CHECK_OK(datamunge_stats_UStatistic_init(&u, 1, complete));
  datamunge_stats_UStatisticLaw law;
  CHECK_OK(datamunge_stats_UStatistic_two_point_law(&u, 4, -1, 1, 0.25, first, NULL, &law));
  CHECK(law.rows == 5 && law.sample_size == 4);
  CHECK_NEAR(law.target, -0.5, 1e-14);
  CHECK_NEAR(law.mean, -0.5, 1e-14);
  CHECK_NEAR(law.variance, 0.25 * 0.75 * 4 / 4, 1e-14);
  CHECK_NEAR(law.first_order_variance, 0.25 * 0.75 * 4 / 4, 1e-14);
  CHECK_NEAR(law.estimate[2], 0, 1e-14);
  datamunge_stats_UStatisticLaw_free(&law);
  CHECK_STATUS(datamunge_stats_UStatistic_two_point_law(&u, 4, 1, 1, 0.25, first, NULL, &law),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "UStatistic::two_point_law: invalid population or sample size");
  return check_finish();
}
