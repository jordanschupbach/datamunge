/* C tests for datamunge/algorithms/approximate_counting.h. */
#include <datamunge/algorithms/approximate_counting.h>
#include <datamunge/base/alloc.h>

#include "../check.h"

static datamunge_status mt_next(void* engine, uint64_t* out) {
  *out = datamunge_random_MersenneTwister64_next((datamunge_random_MersenneTwister64*)engine);
  return DATAMUNGE_OK;
}

int main(void) {
  datamunge_algorithms_MorrisCounter c;
  CHECK_OK(datamunge_algorithms_MorrisCounter_init(&c, 2.0));
  CHECK(c.exponent == 0.0 && datamunge_algorithms_MorrisCounter_estimate(&c) == 0.0);
  CHECK(datamunge_algorithms_MorrisCounter_register_bits(&c) == 0);
  static datamunge_random_MersenneTwister64 mt;
  datamunge_random_MersenneTwister64_seed(&mt, 1);
  datamunge_random_Source src = datamunge_random_source(mt_next, &mt);
  /* The first event always increments (probability 2^0 = 1). */
  CHECK_OK(datamunge_algorithms_MorrisCounter_increment(&c, &src));
  CHECK(c.exponent == 1.0 && datamunge_algorithms_MorrisCounter_estimate(&c) == 1.0);
  c.exponent = 5.0;
  CHECK(datamunge_algorithms_MorrisCounter_estimate(&c) == 31.0);
  CHECK(datamunge_algorithms_MorrisCounter_register_bits(&c) == 3);

  /* Mean of many estimates after 1000 events is close to 1000 (unbiased). */
  double sum = 0.0;
  const int reps = 4000;
  for (int r = 0; r < reps; ++r) {
    CHECK_OK(datamunge_algorithms_MorrisCounter_init(&c, 1.1));
    CHECK_OK(datamunge_algorithms_MorrisCounter_add(&c, 1000, &src));
    sum += datamunge_algorithms_MorrisCounter_estimate(&c);
  }
  CHECK_NEAR(sum / reps, 1000.0, 30.0);
  CHECK_OK(datamunge_algorithms_MorrisCounter_init(&c, 2.0));
  CHECK_OK(datamunge_algorithms_MorrisCounter_add(&c, 0, &src));
  CHECK(c.exponent == 0.0);

  CHECK(datamunge_algorithms_morris_variance(10.0, 2.0) == 45.0);

  /* Exact pmf: after 2 events in base 2, P(c=1) = 1/2, P(c=2) = 1/2. */
  double* p = NULL;
  CHECK_OK(datamunge_algorithms_morris_exponent_pmf(2, 2.0, 3, &p));
  CHECK(p[0] == 0.0 && p[1] == 0.5 && p[2] == 0.5 && p[3] == 0.0);
  datamunge_free(p);
  CHECK_OK(datamunge_algorithms_morris_exponent_pmf(50, 1.5, 4, &p));
  double total = 0.0;
  for (int k = 0; k <= 4; ++k) total += p[k];
  CHECK_NEAR(total, 1.0, 1e-12);
  datamunge_free(p);

  CHECK_STATUS(datamunge_algorithms_MorrisCounter_init(&c, 1.0), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "MorrisCounter: base must be greater than 1");
  CHECK_STATUS(datamunge_algorithms_morris_exponent_pmf(2, NAN, 3, &p), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "morris_exponent_pmf: base must be greater than 1");
  return check_finish();
}
