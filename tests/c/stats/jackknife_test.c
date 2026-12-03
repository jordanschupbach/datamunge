/* C tests for datamunge/stats/jackknife.h. */
#include <datamunge/stats/jackknife.h>

#include <math.h>

#include "../check.h"

static datamunge_status mean(const double* x, size_t n, double* out, void* user) {
  size_t* calls = user;
  if (calls) ++*calls;
  double s = 0;
  for (size_t i = 0; i < n; ++i) s += x[i];
  *out = s / (double)n;
  return DATAMUNGE_OK;
}

static datamunge_status failing(const double* x, size_t n, double* out, void* user) {
  (void)x;
  (void)n;
  (void)user;
  *out = 0;
  return datamunge_error(DATAMUNGE_RUNTIME_ERROR, "statistic failed");
}

int main(void) {
  const double x[5] = {1, 2, 3, 4, 10};
  datamunge_stats_JackknifeResult r;
  CHECK_OK(datamunge_stats_jackknife(x, 5, mean, NULL, &r));
  /* The mean is unbiased: zero bias, SE = sd / sqrt(n). */
  CHECK(r.estimate == 4 && r.n == 5 && r.leave_one_out[4] == 2.5);
  CHECK_NEAR(r.bias, 0, 1e-12);
  CHECK_NEAR(r.standard_error, sqrt(12.5 / 5), 1e-12);
  CHECK_NEAR(r.pseudo_values[4], 10, 1e-12);
  datamunge_stats_JackknifeResult_free(&r);
  const datamunge_stats_JackknifeLimits tight = {4, 0};
  CHECK_STATUS(datamunge_stats_jackknife_checked(x, 5, mean, NULL, tight, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "jackknife complete input cap");
  CHECK_STATUS(datamunge_stats_jackknife(x, 1, mean, NULL, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_stats_jackknife(x, 5, failing, NULL, &r), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "statistic failed");
  CHECK(r.leave_one_out == NULL);

  /* Delete-2 exactly: C(5, 2) = 10 subsets. */
  const datamunge_stats_DeleteDJackknifeOptions o = {2, 2000, 42};
  datamunge_stats_DeleteDJackknifeResult dr;
  size_t calls = 0;
  CHECK_OK(datamunge_stats_jackknife_delete_d(x, 5, mean, &calls, o, &dr));
  CHECK(dr.complete && dr.num_subsets == 10 && dr.d == 2 && calls == 11);
  /* For the mean, the delete-d SE equals sd / sqrt(n) as well. */
  CHECK_NEAR(dr.standard_error, sqrt(12.5 / 5), 1e-12);
  const datamunge_stats_JackknifeLimits none = {0, 0};
  datamunge_stats_DeleteDJackknifeTrace t;
  CHECK_OK(datamunge_stats_jackknife_delete_d_trace(x, 5, mean, NULL, o, none, &t));
  CHECK(t.replicate_count == 10 && t.deletion_sets[0] == 0 && t.deletion_sets[1] == 1 && t.deletion_sets[19] == 4);
  CHECK(t.evaluations == 11 && t.replicates[0] == 17.0 / 3);
  datamunge_stats_DeleteDJackknifeTrace_free(&t);
  /* Random subsets when C(n, d) exceeds the ceiling. */
  const datamunge_stats_DeleteDJackknifeOptions mc = {2, 7, 3};
  CHECK_OK(datamunge_stats_jackknife_delete_d_trace(x, 5, mean, NULL, mc, none, &t));
  CHECK(!t.result.complete && t.replicate_count == 7);
  for (size_t k = 0; k < 7; ++k) CHECK(t.deletion_sets[2 * k] < t.deletion_sets[2 * k + 1]);
  datamunge_stats_DeleteDJackknifeTrace_free(&t);
  const datamunge_stats_DeleteDJackknifeOptions bad = {5, 10, 1};
  CHECK_STATUS(datamunge_stats_jackknife_delete_d(x, 5, mean, NULL, bad, &dr), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "jackknife delete-d controls");
  return check_finish();
}
