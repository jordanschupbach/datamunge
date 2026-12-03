/** @file permutation_test_test.c
 *  @brief C tests for the permutation test (datamunge/stats/permutation_test.h). */
#include <datamunge/stats/permutation_test.h>

#include "../check.h"

/** @brief Sum of the first group (a statistic that depends on the labeling). */
static datamunge_status first_sum(const double* a, size_t na, const double* b, size_t nb, void* user, double* out) {
  (void)b;
  (void)nb;
  ++*(int*)user;
  double s = 0;
  for (size_t i = 0; i < na; ++i) s += a[i];
  *out = s;
  return DATAMUNGE_OK;
}

/** @brief A statistic that fails. */
static datamunge_status failing(const double* a, size_t na, const double* b, size_t nb, void* user, double* out) {
  (void)a; (void)na; (void)b; (void)nb; (void)user; (void)out;
  return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "statistic failed");
}

int main(void) {
  const double x[3] = {1, 2, 3}, y[3] = {4, 5, 6};
  datamunge_stats_PermutationTestOptions o = datamunge_stats_permutation_test_options_default();
  CHECK(o.num_permutations == 5000 && o.seed == 42 && o.alternative == DATAMUNGE_STATS_ALTERNATIVE_TWO_SIDED);
  o.num_permutations = 999;
  datamunge_stats_PermutationTestResult r;
  CHECK_OK(datamunge_stats_permutation_test_two_sample(x, 3, y, 3, NULL, NULL, &o, &r));
  CHECK(r.observed == -3.0 && r.num_permutations == 999);
  /* Exact p for |mean difference| >= 3 is 2/20; the Monte Carlo estimate is close. */
  CHECK_NEAR(r.p_value, 0.1, 0.04);
  CHECK_NEAR(r.null_mean, 0.0, 0.2);
  CHECK(r.null_sd > 0);
  for (size_t b = 0; b < r.num_permutations; ++b) CHECK(fabs(r.null_distribution[b]) <= 3.0 + 1e-12);
  datamunge_stats_PermutationTestResult_free(&r);
  datamunge_stats_PermutationTestResult_free(NULL);

  int calls = 0;
  o.num_permutations = 50;
  o.alternative = DATAMUNGE_STATS_ALTERNATIVE_LESS;
  datamunge_stats_PermutationTrace t;
  CHECK_OK(datamunge_stats_permutation_test_trace(x, 3, y, 3, first_sum, &calls, &o, 0, &t));
  CHECK(calls == 51 && t.draw_count == 50 && t.group_size == 3);
  CHECK(t.result.observed == 6.0);
  size_t extreme = 0;
  for (size_t d = 0; d < t.draw_count; ++d) {
    double s = 0;
    for (size_t i = 0; i < 3; ++i) s += t.first_groups[d * 3 + i] + 1.0; /* pooled values are id + 1 */
    CHECK(s == t.statistics[d] && s == t.result.null_distribution[d]);
    CHECK(t.extreme[d] == (s <= 6.0));
    extreme += t.extreme[d];
  }
  CHECK(t.result.p_value == (double)(1 + extreme) / 51.0);
  datamunge_stats_PermutationTrace_free(&t);
  CHECK_STATUS(datamunge_stats_permutation_test_trace(x, 3, y, 3, NULL, NULL, &o, 199, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "permutation history policy");

  CHECK_STATUS(datamunge_stats_permutation_test_two_sample(x, 3, y, 3, failing, NULL, &o, &r), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "statistic failed");
  CHECK_STATUS(datamunge_stats_permutation_test_two_sample(x, 0, y, 3, NULL, NULL, &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "permutation_test_two_sample: both samples must be non-empty");
  o.num_permutations = 0;
  CHECK_STATUS(datamunge_stats_permutation_test_two_sample(x, 3, y, 3, NULL, NULL, &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "permutation_test_two_sample: num_permutations must be >= 1");
  o.num_permutations = 10;
  const double bad[2] = {1, NAN};
  CHECK_STATUS(datamunge_stats_permutation_test_two_sample(x, 3, bad, 2, NULL, NULL, &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "permutation finite samples required");
  const double huge[2] = {1.7e308, 1.7e308}, small[1] = {-1.7e308};
  o.alternative = DATAMUNGE_STATS_ALTERNATIVE_GREATER;
  /* The means stay finite (long double fallback) but their difference overflows. */
  CHECK_STATUS(datamunge_stats_permutation_test_two_sample(huge, 2, small, 1, NULL, NULL, &o, &r),
               DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "permutation nonfinite observed statistic");
  return check_finish();
}
