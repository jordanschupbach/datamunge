/** @file number_theory_advanced_test.c
 *  @brief C tests for number_theory_advanced.h. */
#include "../check.h"
#include <datamunge/algorithms/number_theory_advanced.h>

int main(void) {
  bool p = true;
  uint64_t n;
  int primes = 0;
  CHECK_OK(datamunge_algorithms_aks_is_prime(0, &p));
  CHECK(!p);
  CHECK_OK(datamunge_algorithms_aks_is_prime(2, &p));
  CHECK(p);
  CHECK_OK(datamunge_algorithms_aks_is_prime(31, &p));
  CHECK(p);
  CHECK_OK(datamunge_algorithms_aks_is_prime(1024, &p));
  CHECK(!p);
  CHECK_OK(datamunge_algorithms_aks_is_prime(561, &p));
  CHECK(!p);
  for (n = 0; n < 200; ++n) {
    CHECK_OK(datamunge_algorithms_aks_is_prime(n, &p));
    primes += p;
  }
  CHECK(primes == 46);
  return check_finish();
}
