/** @file lucas_primality_test.c
 *  @brief C tests for lucas_primality.h. */
#include "../check.h"
#include <datamunge/algorithms/lucas_primality.h>
#include <datamunge/base/alloc.h>

int main(void) {
  bool p = false;
  datamunge_algorithms_LucasPrimalityAnalysis a;
  datamunge_algorithms_LucasPrimalityTrace t;
  datamunge_algorithms_LucasPrimalityAnalysis* rows = NULL;
  size_t n = 0, i, primes = 0;
  CHECK_OK(datamunge_algorithms_lucas_primality_test(97, &p));
  CHECK(p);
  CHECK_OK(datamunge_algorithms_lucas_primality_test(91, &p));
  CHECK(!p);
  CHECK_OK(datamunge_algorithms_lucas_primality_test(2, &p));
  CHECK(p);

  CHECK_OK(datamunge_algorithms_lucas_primality_analyze(97, 1000000, 100000, &a));
  CHECK(a.stop == DATAMUNGE_ALGORITHMS_LUCAS_PRIME_CERTIFICATE && a.witness == 5 && a.factor_count == 2);
  CHECK(a.factors[0].prime == 2 && a.factors[0].exponent == 5 && a.factors[1].prime == 3);
  CHECK_OK(datamunge_algorithms_lucas_primality_analyze(91, 1000000, 100000, &a));
  CHECK(a.stop == DATAMUNGE_ALGORITHMS_LUCAS_COMPOSITE_FERMAT && a.composite_base == 2 && a.conclusive);
  CHECK_OK(datamunge_algorithms_lucas_primality_analyze(97, 0, 100000, &a));
  CHECK(a.stop == DATAMUNGE_ALGORITHMS_LUCAS_FACTOR_BUDGET && !a.conclusive && a.remaining == 96);
  CHECK_OK(datamunge_algorithms_lucas_primality_analyze(97, 100, 0, &a));
  CHECK(a.stop == DATAMUNGE_ALGORITHMS_LUCAS_BASE_BUDGET && a.factorization_complete);
  CHECK_OK(datamunge_algorithms_lucas_primality_analyze(10, 0, 0, &a));
  CHECK(a.stop == DATAMUNGE_ALGORITHMS_LUCAS_EVEN_COMPOSITE);

  CHECK_OK(datamunge_algorithms_lucas_primality_trace(97, 1000000, 100000, 0, &t));
  CHECK(t.analysis.prime && t.base_count == 4 && t.bases[3].accepted && t.bases[3].base == 5);
  CHECK(t.captured_entries == 1 + t.factor_step_count + t.power_count + t.base_count);
  datamunge_algorithms_LucasPrimalityTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_lucas_primality_trace(97, 1000000, 100000, 3, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Lucas: trace quota");

  CHECK_OK(datamunge_algorithms_lucas_primality_census(1, 100, &rows, &n));
  CHECK(n == 100);
  for (i = 0; i < n; ++i) primes += rows[i].prime;
  CHECK(primes == 25);
  datamunge_free(rows);
  CHECK_STATUS(datamunge_algorithms_lucas_primality_census(5, 4, &rows, &n), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_algorithms_lucas_primality_census(0, 10000, &rows, &n), DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
