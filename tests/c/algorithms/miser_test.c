/** @file miser_test.c
 *  @brief C tests for MISER stratified integration. */
#include <datamunge/algorithms/miser.h>

#include "../check.h"

static datamunge_status constant2(const double* p, size_t d, void* user, double* v) {
  (void)p;
  (void)d;
  ++*(int*)user;
  *v = 2.0;
  return DATAMUNGE_OK;
}

static datamunge_status linear(const double* p, size_t d, void* user, double* v) {
  (void)d;
  (void)user;
  *v = p[0] + p[1];
  return DATAMUNGE_OK;
}

static datamunge_status bad(const double* p, size_t d, void* user, double* v) {
  (void)p;
  (void)d;
  (void)user;
  *v = NAN;
  return DATAMUNGE_OK;
}

int main(void) {
  const double lo[2] = {0, 0}, hi[2] = {1, 1}, hi3[2] = {1, 3};
  datamunge_algorithms_MiserResult r;
  int count = 0;
  CHECK_OK(datamunge_algorithms_miser_integrate(constant2, &count, lo, hi3, 2, 20, 1, &r));
  CHECK(count == 20);
  CHECK_NEAR(r.value, 6.0, 1e-12);
  CHECK(r.variance == 0);

  count = 0;
  datamunge_algorithms_MiserTrace t;
  CHECK_OK(datamunge_algorithms_miser_trace(constant2, &count, lo, hi, 1, 128, 1, 1000000, &t));
  CHECK(count == 128 && t.evaluations == 128 && t.sample_count == 128);
  CHECK(t.nodes[0].pilot_calls == 16 && t.nodes[0].left_calls + t.nodes[0].right_calls == 112);
  CHECK(t.node_count == 3);
  CHECK(t.captured_entries == 2 + 3 * 3 + 128 * 2);
  CHECK(t.samples[0].pilot && !t.samples[127].pilot);
  datamunge_algorithms_MiserTrace_free(&t);
  CHECK(t.nodes == NULL);

  CHECK_OK(datamunge_algorithms_miser_integrate(linear, NULL, lo, hi, 2, 4000, 7, &r));
  CHECK_NEAR(r.value, 1.0, 0.05);

  CHECK_STATUS(datamunge_algorithms_miser_integrate(constant2, &count, lo, hi, 2, 1, 1, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "MISER: nonempty matching box and at least two calls required");
  CHECK_STATUS(datamunge_algorithms_miser_integrate(constant2, &count, hi, lo, 2, 10, 1, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "MISER: finite increasing bounds required");
  CHECK_STATUS(datamunge_algorithms_miser_integrate(bad, NULL, lo, hi, 2, 10, 1, &r), DATAMUNGE_DOMAIN_ERROR);
  CHECK_STR(datamunge_last_error(), "MISER: nonfinite callback result");
  CHECK_STATUS(datamunge_algorithms_miser_trace(constant2, &count, lo, hi, 2, 10, 1, 8, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "MISER: capture quota exceeded");

  double g;
  const double centre[2] = {.5, .5};
  CHECK_OK(datamunge_algorithms_miser_gaussian(centre, 2, &g));
  CHECK(g == 1.0);
  CHECK_STATUS(datamunge_algorithms_miser_gaussian(centre, 1, &g), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_NEAR(datamunge_algorithms_miser_gaussian_integral(), 3.141592653589793 / 200, 1e-12);

  const long budgets[2] = {2000, 100};
  datamunge_algorithms_MiserComparison c[2];
  CHECK_OK(datamunge_algorithms_miser_gaussian_comparison(budgets, 2, 2, c));
  CHECK(c[0].calls == 2000 && c[1].replicates == 2 && c[0].miser_rms >= 0 && c[0].plain_rms > 0);
  CHECK_STATUS(datamunge_algorithms_miser_gaussian_comparison(budgets, 2, 0, c), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_algorithms_miser_gaussian_comparison(budgets, 2, 10001, c), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "miser_gaussian_comparison: replicate cap exceeded");
  return check_finish();
}
