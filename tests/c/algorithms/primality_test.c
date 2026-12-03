/** @file primality_test.c
 *  @brief The C seeded Fermat test: filters, witnesses, Carmichael numbers, traces and censuses. */
#include <datamunge/algorithms/primality.h>

#include "../check.h"

int main(void) {
  const uint64_t seed = 0x9E3779B97F4A7C15ULL;
  datamunge_algorithms_FermatBaseResult b;
  CHECK_OK(datamunge_algorithms_fermat_base_test(341, 2, &b));
  CHECK(b.residue == 1 && b.passes && b.common_divisor == 1); /* 341 = 11 * 31 is a base-2 pseudoprime */
  CHECK_OK(datamunge_algorithms_fermat_base_test(15, 2, &b));
  CHECK(b.residue == 4 && !b.passes);
  CHECK_OK(datamunge_algorithms_fermat_base_test(15, 6, &b));
  CHECK(b.common_divisor == 3);
  CHECK_STATUS(datamunge_algorithms_fermat_base_test(15, 15, &b), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Fermat base requires n>=2 and 1<=base<n");
  CHECK_STATUS(datamunge_algorithms_fermat_base_test(1, 0, &b), DATAMUNGE_INVALID_ARGUMENT);

  datamunge_algorithms_FermatPrimalityOutcome o;
  CHECK_OK(datamunge_algorithms_fermat_probable_prime_work(1, 20, seed, &o));
  CHECK(!o.probable_prime && o.stop == DATAMUNGE_ALGORITHMS_FERMAT_PRIMALITY_BELOW_TWO && o.completed_rounds == 0);
  CHECK_OK(datamunge_algorithms_fermat_probable_prime_work(3, 20, seed, &o));
  CHECK(o.probable_prime && o.stop == DATAMUNGE_ALGORITHMS_FERMAT_PRIMALITY_SMALL_PRIME);
  CHECK_OK(datamunge_algorithms_fermat_probable_prime_work(100, 20, seed, &o));
  CHECK(!o.probable_prime && o.stop == DATAMUNGE_ALGORITHMS_FERMAT_PRIMALITY_EVEN);
  CHECK_OK(datamunge_algorithms_fermat_probable_prime_work(1000003, 20, seed, &o));
  CHECK(o.probable_prime && o.completed_rounds == 20 && o.stop == DATAMUNGE_ALGORITHMS_FERMAT_PRIMALITY_ROUND_LIMIT);
  CHECK(o.last_base >= 2 && o.last_base < 1000003 - 1 && o.last_residue == 1);
  CHECK_OK(datamunge_algorithms_fermat_probable_prime_work(1000001, 20, seed, &o)); /* 101 * 9901 */
  CHECK(!o.probable_prime && o.stop == DATAMUNGE_ALGORITHMS_FERMAT_PRIMALITY_WITNESS && o.completed_rounds >= 1);
  CHECK_STATUS(datamunge_algorithms_fermat_probable_prime_work(7, 0, seed, &o), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Fermat primality rounds must be positive");

  /* Same seed, same bases. */
  datamunge_algorithms_FermatPrimalityTrace t, u;
  CHECK_OK(datamunge_algorithms_fermat_probable_prime_trace(1000003, 5, 7, 0, &t));
  CHECK_OK(datamunge_algorithms_fermat_probable_prime_trace(1000003, 5, 7, 0, &u));
  CHECK(t.row_count == 5 && t.captured_entries == 5 && u.row_count == 5);
  for (size_t i = 0; i < t.row_count; ++i) CHECK(t.rows[i].base == u.rows[i].base && t.rows[i].passes);
  CHECK(t.outcome.last_base == t.rows[4].base);
  datamunge_algorithms_FermatPrimalityTrace_free(&t);
  datamunge_algorithms_FermatPrimalityTrace_free(&u);
  CHECK(t.rows == NULL);
  CHECK_STATUS(datamunge_algorithms_fermat_probable_prime_trace(1000003, 5, 7, 4, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Fermat primality capture record limit exceeded");
  CHECK(t.rows == NULL && t.row_count == 0);
  CHECK_OK(datamunge_algorithms_fermat_probable_prime_trace(1000003, 40, 7, 64, &t));
  CHECK(t.row_count == 40);
  datamunge_algorithms_FermatPrimalityTrace_free(&t);

  /* Carmichael 561 = 3 * 11 * 17: every coprime base passes. */
  datamunge_algorithms_FermatBaseCensus c;
  CHECK_OK(datamunge_algorithms_fermat_base_census(561, 1, 561, 0, &c));
  CHECK(c.total == 560 && c.coprime == 320 && c.passes == 320);
  CHECK_OK(datamunge_algorithms_fermat_base_census(13, 5, 5, 1, &c));
  CHECK(c.total == 0);
  CHECK_STATUS(datamunge_algorithms_fermat_base_census(561, 1, 561, 100, &c), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Fermat census work limit exceeded");
  CHECK_STATUS(datamunge_algorithms_fermat_base_census(561, 0, 5, 0, &c), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_algorithms_fermat_base_census(561, 6, 5, 0, &c), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_algorithms_fermat_base_census(561, 1, 562, 0, &c), DATAMUNGE_INVALID_ARGUMENT);

  CHECK_STR(datamunge_algorithms_fermat_primality_stop_name(DATAMUNGE_ALGORITHMS_FERMAT_PRIMALITY_ROUND_LIMIT), "rounds passed");
  CHECK_STR(datamunge_algorithms_fermat_primality_stop_name(DATAMUNGE_ALGORITHMS_FERMAT_PRIMALITY_BELOW_TWO), "below two");
  CHECK_STR(datamunge_algorithms_fermat_primality_stop_name((datamunge_algorithms_FermatPrimalityStop)11), "unknown");
  return check_finish();
}
