/** @file nested_sampling_test.c
 *  @brief C tests for nested sampling. */
#include <datamunge/algorithms/nested_sampling.h>

#include "../check.h"

static datamunge_status demo(const double* p, size_t d, void* user, double* v) {
  (void)user;
  return datamunge_algorithms_nested_sampling_demo_log_likelihood(p, d, v);
}

static datamunge_status flat(const double* p, size_t d, void* user, double* v) {
  (void)p;
  (void)d;
  ++*(size_t*)user;
  *v = 0;
  return DATAMUNGE_OK;
}

static datamunge_status bad(const double* p, size_t d, void* user, double* v) {
  (void)p;
  (void)d;
  (void)user;
  *v = INFINITY;
  return DATAMUNGE_OK;
}

int main(void) {
  const double lo[2] = {-10, -10}, hi[2] = {10, 10};
  datamunge_algorithms_NestedSamplingResult r;
  CHECK_OK(datamunge_algorithms_nested_sampling(demo, NULL, lo, hi, 2, 100, 3000, 1, 30, 1e-4, &r));
  CHECK_NEAR(r.log_evidence, datamunge_algorithms_nested_sampling_demo_log_evidence(), 0.5);
  CHECK(r.sample_count == r.iterations + 100);
  double total = 0;
  for (size_t i = 0; i < r.sample_count; ++i) total += exp(r.log_weights[i]);
  CHECK_NEAR(total, 1.0, 1e-9);
  datamunge_algorithms_NestedSamplingResult_free(&r);
  CHECK(r.samples == NULL);

  /* constant likelihood: evidence exactly 1, zero information */
  size_t calls = 0;
  datamunge_algorithms_NestedSamplingTrace t;
  CHECK_OK(datamunge_algorithms_nested_sampling_trace(flat, &calls, lo, hi, 2, 5, 10, 3, 4, 0, 0, &t));
  CHECK_NEAR(t.result.log_evidence, 0.0, 1e-12);
  CHECK(t.iteration_count == 10 && t.proposal_count == 40 && t.final_count == 5 && t.initial_count == 5);
  CHECK(t.likelihood_calls == calls);
  CHECK(t.result.information == 0.0 || t.result.information < 1e-12);
  datamunge_algorithms_NestedSamplingTrace_free(&t);

  CHECK_STATUS(datamunge_algorithms_nested_sampling(demo, NULL, lo, hi, 2, 1, 10, 1, 30, 0, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "nested sampling: invalid complete controls");
  CHECK_STATUS(datamunge_algorithms_nested_sampling(demo, NULL, hi, lo, 2, 5, 10, 1, 30, 0, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "nested sampling: finite positive widths required");
  CHECK_STATUS(datamunge_algorithms_nested_sampling(bad, NULL, lo, hi, 2, 5, 10, 1, 30, 0, &r), DATAMUNGE_DOMAIN_ERROR);
  CHECK_STR(datamunge_last_error(), "nested sampling: callback must return finite or -infinity");
  CHECK_STATUS(datamunge_algorithms_nested_sampling_trace(flat, &calls, lo, hi, 2, 5, 10, 3, 4, 20, 0, &t),
               DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "nested sampling: capture quota");
  const double pt[1] = {0};
  double v;
  CHECK_STATUS(datamunge_algorithms_nested_sampling_demo_log_likelihood(pt, 1, &v), DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
