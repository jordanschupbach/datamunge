/* C tests for datamunge/algorithms/quadratic_sieve.h. */
#include <datamunge/algorithms/quadratic_sieve.h>

#include "../check.h"

int main(void) {
  datamunge_algorithms_QuadraticSieveOptions o = datamunge_algorithms_QuadraticSieveOptions_default();
  datamunge_algorithms_QuadraticSieveResult r;
  uint64_t f = 0;
  CHECK(o.max_windows == 120 && o.max_sieve_values == 10000000 && o.max_trace_entries == 1000000);

  /* The documented example: 77 with base bound 3 -> dependency X = 9, Y = 2, factor 7. */
  o.factor_base_bound = 3;
  CHECK_OK(datamunge_algorithms_quadratic_sieve_trace(77, &o, &r));
  CHECK(r.factor == 7 && r.found);
  CHECK(r.dependency_count >= 1);
  if (r.dependency_count) CHECK(r.dependencies[0].X == 9 && r.dependencies[0].Y == 2);
  CHECK(r.relation_count >= 1 && r.relations[0].exponent_count == r.factor_base_size);
  datamunge_algorithms_QuadraticSieveResult_free(&r);

  /* A semiprime of two larger primes. */
  CHECK_OK(datamunge_algorithms_quadratic_sieve(1000003ULL * 999983ULL, &f));
  CHECK(f == 1000003ULL || f == 999983ULL);
  CHECK_OK(datamunge_algorithms_quadratic_sieve_run(1000003ULL * 999983ULL, NULL, &r));
  CHECK(r.found && r.relations == NULL && r.dependency_count == 0 && r.windows >= 1);
  datamunge_algorithms_QuadraticSieveResult_free(&r);

  /* Shortcuts: even, perfect square, small prime divisor. */
  CHECK_OK(datamunge_algorithms_quadratic_sieve(1000, &f));
  CHECK(f == 2);
  CHECK_OK(datamunge_algorithms_quadratic_sieve_run(10201, NULL, &r)); /* 101^2 */
  CHECK(r.factor == 101 && r.found && r.factor_base == NULL);
  datamunge_algorithms_QuadraticSieveResult_free(&r);
  CHECK_OK(datamunge_algorithms_quadratic_sieve(2, &f));
  CHECK(f == 2);

  CHECK_STATUS(datamunge_algorithms_quadratic_sieve(1, &f), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "quadratic_sieve: invalid integer or hard policy");
  o = datamunge_algorithms_QuadraticSieveOptions_default();
  o.factor_base_bound = 1;
  CHECK_STATUS(datamunge_algorithms_quadratic_sieve_run(77, &o, &r), DATAMUNGE_INVALID_ARGUMENT);
  o.factor_base_bound = 0;
  o.max_sieve_values = 10;
  CHECK_STATUS(datamunge_algorithms_quadratic_sieve_run(1000003ULL * 999983ULL, &o, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "quadratic_sieve: sieve allocation policy");
  o = datamunge_algorithms_QuadraticSieveOptions_default();
  o.max_trace_entries = 5;
  CHECK_STATUS(datamunge_algorithms_quadratic_sieve_trace(1000003ULL * 999983ULL, &o, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "quadratic_sieve: history policy");
  return check_finish();
}
