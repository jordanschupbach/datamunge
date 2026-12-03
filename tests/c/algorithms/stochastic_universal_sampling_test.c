/** @file stochastic_universal_sampling_test.c
 *  @brief C tests for datamunge/algorithms/stochastic_universal_sampling.h. */
#include "../check.h"

#include <datamunge/algorithms/selection_rng.h>
#include <datamunge/algorithms/stochastic_universal_sampling.h>

int main(void) {
  const double w[4] = {1.0, 0.0, 2.0, 1.0};
  datamunge_algorithms_SUSRun r;
  CHECK_OK(datamunge_algorithms_sus_run(w, 4, 8, 42, NULL, 1, &r));
  CHECK(r.pick_count == 8 && r.population == 4);
  /* Equal spacing gives counts within one of the expectation n*w/total = 2, 0, 4, 2. */
  CHECK(r.counts[0] == 2 && r.counts[1] == 0 && r.counts[2] == 4 && r.counts[3] == 2);
  CHECK(r.cumulative[3] == 2.0L && r.cumulative[0] == 0.5L);
  CHECK(r.expected[2] == 4.0L);
  CHECK(r.spacing == 0.25L && r.random_words == 1);
  datamunge_algorithms_SelRng rng = datamunge_algorithms_SelRng_init(42);
  CHECK(r.unit_offset == datamunge_algorithms_SelRng_uniform(&rng));
  CHECK(r.pointer_count == 8 && r.pointers[0].pick == 0 && r.pointers[7].pick == 7);
  for (size_t i = 1; i < r.pick_count; ++i) CHECK(r.indices[i - 1] <= r.indices[i]);
  datamunge_algorithms_SUSRun_free(&r);
  CHECK(r.indices == NULL);
  datamunge_algorithms_SUSRun_free(NULL);

  CHECK_OK(datamunge_algorithms_sus_run(w, 4, 0, 1, NULL, 0, &r));
  CHECK(r.pick_count == 0 && r.random_words == 0 && r.spacing == 0 && r.counts[0] == 0);
  datamunge_algorithms_SUSRun_free(&r);

  CHECK_STATUS(datamunge_algorithms_sus_run(w, 4, -1, 1, NULL, 0, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "SUS: negative picks");
  const double neg[2] = {1.0, -1.0};
  CHECK_STATUS(datamunge_algorithms_sus_run(neg, 2, 1, 1, NULL, 0, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "SUS: finite nonnegative weights");
  const double zero[2] = {0.0, 0.0};
  CHECK_STATUS(datamunge_algorithms_sus_run(zero, 2, 1, 1, NULL, 0, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "SUS: positive total");
  datamunge_algorithms_SUSOptions o = datamunge_algorithms_SUSOptions_default();
  CHECK(o.max_picks == 1000000);
  o.max_records = 3;
  CHECK_STATUS(datamunge_algorithms_sus_run(w, 4, 4, 1, &o, 1, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "SUS: complete geometry");
  CHECK_OK(datamunge_algorithms_sus_run(w, 4, 4, 1, &o, 0, &r));
  datamunge_algorithms_SUSRun_free(&r);
  const double tiny[2] = {1e308, 5e-324};
  CHECK_STATUS(datamunge_algorithms_sus_run(tiny, 2, 1, 1, NULL, 0, &r), DATAMUNGE_OVERFLOW);
  return check_finish();
}
