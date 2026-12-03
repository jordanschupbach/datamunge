/* C tests for algorithms/sieve_of_atkin.h. */
#include <datamunge/algorithms/sieve_of_atkin.h>
#include <datamunge/base/alloc.h>

#include "../check.h"

int main(void) {
  uint64_t* primes = NULL;
  size_t count = 0;
  datamunge_algorithms_SieveWork w;
  datamunge_algorithms_AtkinForm form = DATAMUNGE_ALGORITHMS_ATKIN_FOUR_X_SQUARED_PLUS_Y_SQUARED;
  double v;

  CHECK_OK(datamunge_algorithms_atkin_primes(1, &primes, &count));
  CHECK(count == 0 && primes == NULL);
  CHECK_OK(datamunge_algorithms_atkin_primes(30, &primes, &count));
  CHECK(count == 10);
  CHECK(primes[0] == 2 && primes[1] == 3 && primes[2] == 5 && primes[9] == 29);
  datamunge_free(primes);
  CHECK_OK(datamunge_algorithms_atkin_primes(100000, &primes, &count));
  CHECK(count == 9592);
  datamunge_free(primes);

  CHECK_OK(datamunge_algorithms_atkin_sieve_work(1000000, &w));
  CHECK(w.limit == 1000000 && w.primes == 78498 && w.crossings == 0 && w.lattice_points > 0);
  CHECK(w.toggles <= w.lattice_points);
  CHECK_OK(datamunge_algorithms_eratosthenes_sieve_work(1000000, &w));
  CHECK(w.primes == 78498 && w.crossings > 0 && w.lattice_points == 0);
  CHECK_OK(datamunge_algorithms_eratosthenes_sieve_work(1, &w));
  CHECK(w.limit == 1 && w.primes == 0);

  CHECK(datamunge_algorithms_atkin_form_for(13, &form) == 1);
  CHECK(form == DATAMUNGE_ALGORITHMS_ATKIN_FOUR_X_SQUARED_PLUS_Y_SQUARED);
  CHECK(datamunge_algorithms_atkin_form_for(19, &form) == 1);
  CHECK(form == DATAMUNGE_ALGORITHMS_ATKIN_THREE_X_SQUARED_PLUS_Y_SQUARED);
  CHECK(datamunge_algorithms_atkin_form_for(11, &form) == 1);
  CHECK(form == DATAMUNGE_ALGORITHMS_ATKIN_THREE_X_SQUARED_MINUS_Y_SQUARED);
  CHECK(datamunge_algorithms_atkin_form_for(12, &form) == 0);
  /* 13 = 4*1 + 9 (one solution); 19 = 3*1 + 16 (one); 11 = 3*4 - 1 (one). */
  CHECK(datamunge_algorithms_atkin_form_representations(13, DATAMUNGE_ALGORITHMS_ATKIN_FOUR_X_SQUARED_PLUS_Y_SQUARED) == 1);
  CHECK(datamunge_algorithms_atkin_form_representations(19, DATAMUNGE_ALGORITHMS_ATKIN_THREE_X_SQUARED_PLUS_Y_SQUARED) == 1);
  CHECK(datamunge_algorithms_atkin_form_representations(11, DATAMUNGE_ALGORITHMS_ATKIN_THREE_X_SQUARED_MINUS_Y_SQUARED) == 1);

  CHECK_OK(datamunge_algorithms_logarithmic_integral(2.0, &v));
  CHECK_NEAR(v, 1.04516378011749278, 1e-13);
  CHECK_OK(datamunge_algorithms_logarithmic_integral(1e6, &v));
  CHECK_NEAR(v, 78627.5491594622, 1e-6);
  CHECK_STATUS(datamunge_algorithms_logarithmic_integral(1.0, &v), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "logarithmic_integral: x must exceed 1");
  CHECK_OK(datamunge_algorithms_riemann_prime_count(1e6, &v));
  CHECK_NEAR(v, 78527.4, 0.1);
  CHECK_OK(datamunge_algorithms_riemann_prime_count(1.0, &v));
  CHECK_NEAR(v, 1.0, 0.0);
  CHECK_STATUS(datamunge_algorithms_riemann_prime_count(0.5, &v), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "riemann_prime_count: x must be at least 1");
  return check_finish();
}
