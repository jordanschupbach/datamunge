/** @file sieve_of_eratosthenes_test.c
 *  @brief The C sieve: prime counts, mask bits, strike accounting, stages and policies. */
#include <datamunge/algorithms/sieve_of_eratosthenes.h>

#include "../check.h"

int main(void) {
  datamunge_algorithms_PrimeSieveRun r;
  CHECK_OK(datamunge_algorithms_prime_sieve_run(30, datamunge_algorithms_PrimeSieveOptions_default(), 1, &r));
  CHECK(r.primes_size == 10 && r.primes[0] == 2 && r.primes[9] == 29);
  CHECK(r.mask_size == 31 && datamunge_algorithms_PrimeSieveRun_is_prime(&r, 29) && !datamunge_algorithms_PrimeSieveRun_is_prime(&r, 27));
  CHECK(!datamunge_algorithms_PrimeSieveRun_is_prime(&r, 0) && !datamunge_algorithms_PrimeSieveRun_is_prime(&r, 1));
  /* p=2: 4..30 (14 strikes), p=3: 9..30 (8), p=5: 25,30 (2). */
  CHECK(r.stages_size == 3 && r.strike_count == 24 && r.strikes_size == 24);
  CHECK(r.stages[0].prime == 2 && r.stages[0].strikes_size == 14 && r.stages[0].newly_composite == 14);
  CHECK(r.stages[1].newly_composite == 4); /* 9, 15, 21, 27 */
  CHECK(r.strikes[r.stages[2].strikes_offset] == 25);
  datamunge_algorithms_PrimeSieveRun_free(&r);
  datamunge_algorithms_PrimeSieveRun_free(NULL);

  CHECK_OK(datamunge_algorithms_prime_sieve_run(1000000, datamunge_algorithms_PrimeSieveOptions_default(), 0, &r));
  CHECK(r.primes_size == 78498 && r.stages == NULL);
  datamunge_algorithms_PrimeSieveRun_free(&r);
  CHECK_OK(datamunge_algorithms_prime_sieve_run(1, datamunge_algorithms_PrimeSieveOptions_default(), 0, &r));
  CHECK(r.mask_size == 0 && r.primes_size == 0);
  datamunge_algorithms_PrimeSieveRun_free(&r);
  CHECK_OK(datamunge_algorithms_prime_sieve_run(2, datamunge_algorithms_PrimeSieveOptions_default(), 0, &r));
  CHECK(r.mask_size == 3 && r.primes_size == 1 && r.strike_count == 0);
  datamunge_algorithms_PrimeSieveRun_free(&r);

  datamunge_algorithms_PrimeSieveOptions o = {10, 0, 0};
  CHECK_STATUS(datamunge_algorithms_prime_sieve_run(11, o, 0, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "sieve: bound");
  o.max_n = 0;
  o.max_strikes = 5;
  CHECK_STATUS(datamunge_algorithms_prime_sieve_run(30, o, 0, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "sieve: strikes");
  o.max_strikes = 0;
  o.max_records = 5;
  CHECK_STATUS(datamunge_algorithms_prime_sieve_run(30, o, 1, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "sieve: records");
  o.max_records = 0;
  CHECK_STATUS(datamunge_algorithms_prime_sieve_run(UINT64_MAX, o, 0, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "sieve: mask capacity");
  return check_finish();
}
