/* C tests for datamunge/algorithms/aks.h. */
#include <datamunge/algorithms/aks.h>
#include <datamunge/base/alloc.h>

#include "../check.h"

int main(void) {
  uint64_t v = 0;
  CHECK_OK(datamunge_algorithms_multiplicative_order(2, 7, &v));
  CHECK(v == 3);
  CHECK_OK(datamunge_algorithms_multiplicative_order(4, 6, &v));
  CHECK(v == 0);
  CHECK_OK(datamunge_algorithms_multiplicative_order(5, 1, &v));
  CHECK(v == 1);
  CHECK_STATUS(datamunge_algorithms_multiplicative_order(5, 0, &v), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "multiplicative_order: r must be positive");

  CHECK(datamunge_algorithms_euler_totient(0) == 0);
  CHECK(datamunge_algorithms_euler_totient(1) == 1);
  CHECK(datamunge_algorithms_euler_totient(36) == 12);
  CHECK(datamunge_algorithms_euler_totient(97) == 96);

  uint64_t b = 0;
  int e = 0;
  datamunge_algorithms_perfect_power(1024, &b, &e);
  CHECK(b == 2 && e == 10);
  datamunge_algorithms_perfect_power(3486784401u, &b, &e); /* 3^20 */
  CHECK(b == 3 && e == 20);
  datamunge_algorithms_perfect_power(97, &b, &e);
  CHECK(b == 97 && e == 1);
  datamunge_algorithms_perfect_power(UINT64_MAX, &b, &e);
  CHECK(b == UINT64_MAX && e == 1);

  CHECK_OK(datamunge_algorithms_aks_r(31, &v));
  CHECK(v == 29);
  CHECK_STATUS(datamunge_algorithms_aks_r(1, &v), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "aks_r: n must be at least 2");

  /* (x+1)^7 mod (x^5 - 1, 7) = x^2 + 1. */
  uint64_t* c = NULL;
  CHECK_OK(datamunge_algorithms_aks_power(1, 7, 5, &c));
  CHECK(c[0] == 1 && c[1] == 0 && c[2] == 1 && c[3] == 0 && c[4] == 0);
  datamunge_free(c);
  /* Large modulus (128-bit-free reduction path). */
  CHECK_OK(datamunge_algorithms_aks_power(3, 18446744073709551557ull, 3, &c)); /* a prime */
  datamunge_free(c);
  bool holds = false;
  CHECK_OK(datamunge_algorithms_aks_congruence_holds(18446744073709551557ull, 3, 3, &holds));
  CHECK(holds);
  CHECK_OK(datamunge_algorithms_aks_congruence_holds(15, 7, 1, &holds));
  CHECK(!holds);
  CHECK_STATUS(datamunge_algorithms_aks_power(1, 1, 5, &c), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "aks_power: n must be at least 2");
  CHECK_STATUS(datamunge_algorithms_aks_power(1, 5, 0, &c), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "aks_power: r must be positive");
  CHECK(c == NULL);

  datamunge_algorithms_AksTrace t;
  CHECK_OK(datamunge_algorithms_aks_trace(1, true, &t));
  CHECK_STR(t.decided_by, "n < 2");
  CHECK(!t.is_prime);
  CHECK_OK(datamunge_algorithms_aks_trace(49, true, &t));
  CHECK_STR(t.decided_by, "perfect power");
  CHECK(t.power_base == 7 && t.power_exponent == 2);
  CHECK_OK(datamunge_algorithms_aks_trace(91, true, &t));
  CHECK_STR(t.decided_by, "small factor");
  CHECK(t.factor == 7);
  CHECK_OK(datamunge_algorithms_aks_trace(7, true, &t));
  CHECK_STR(t.decided_by, "n <= r");
  CHECK(t.is_prime);
  CHECK_OK(datamunge_algorithms_aks_trace(1000003, false, &t));
  CHECK_STR(t.decided_by, "congruences not checked");
  CHECK(!t.is_prime && t.a_max > 0 && t.congruences_checked == 0);
  CHECK_OK(datamunge_algorithms_aks_trace(1009, true, &t));
  CHECK_STR(t.decided_by, "all congruences hold");
  CHECK(t.is_prime && t.congruences_checked == t.a_max);
  return check_finish();
}
