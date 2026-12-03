/** @file number_theory_more_test.c
 *  @brief C tests for Jacobi symbols, Lucas sequences and Baillie-PSW. */
#include <datamunge/algorithms/number_theory_more.h>
#include "../check.h"

static int trial_prime(uint64_t n) {
  if (n < 2) return 0;
  for (uint64_t d = 2; d * d <= n; ++d)
    if (n % d == 0) return 0;
  return 1;
}

int main(void) {
  int j = 0;
  CHECK_OK(datamunge_algorithms_jacobi_symbol(1001, 9907, &j));
  CHECK(j == -1);
  CHECK_OK(datamunge_algorithms_jacobi_symbol(19, 45, &j));
  CHECK(j == 1);
  CHECK_OK(datamunge_algorithms_jacobi_symbol(6, 15, &j));
  CHECK(j == 0);
  CHECK_OK(datamunge_algorithms_jacobi_symbol(-1, 7, &j));
  CHECK(j == -1);
  CHECK_STATUS(datamunge_algorithms_jacobi_symbol(1, 8, &j), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "jacobi_symbol: n must be odd and positive");

  datamunge_algorithms_SelfridgeParameters s;
  CHECK_OK(datamunge_algorithms_selfridge_parameters(19, &s));
  CHECK(s.D == -7 && s.P == 1 && s.Q == 2 && !s.perfect_square);
  CHECK_OK(datamunge_algorithms_selfridge_parameters(49, &s));
  CHECK(s.perfect_square && s.D == 0);
  CHECK_STATUS(datamunge_algorithms_selfridge_parameters(4, &s), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "selfridge_parameters: n must be odd and at least 3");

  /* Fibonacci/Lucas numbers: P = 1, Q = -1; F_10 = 55, L_10 = 123 */
  datamunge_algorithms_LucasTerms t;
  CHECK_OK(datamunge_algorithms_lucas_sequence_mod(10, 1, -1, 1001, &t));
  CHECK(t.U == 55 && t.V == 123 && t.Qk == 1);
  CHECK_OK(datamunge_algorithms_lucas_sequence_mod(0, 1, -1, 1001, &t));
  CHECK(t.U == 0 && t.V == 2 && t.Qk == 1);
  CHECK_OK(datamunge_algorithms_lucas_sequence_mod(5, 1, -1, 1, &t));
  CHECK(t.U == 0 && t.V == 0 && t.Qk == 0);
  CHECK_STATUS(datamunge_algorithms_lucas_sequence_mod(5, 1, -1, 10, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "lucas_sequence_mod: n must be odd");

  int agree = 1;
  for (uint64_t n = 0; n < 5000; ++n) {
    const int p = trial_prime(n);
    if (datamunge_algorithms_baillie_psw(n) != p) agree = 0;
    if (p && !datamunge_algorithms_strong_lucas_probable_prime(n)) agree = 0;
    if (p && !datamunge_algorithms_lucas_probable_prime(n)) agree = 0;
  }
  CHECK(agree);
  CHECK(!datamunge_algorithms_baillie_psw(3215031751ULL)); /* strong pseudoprime to 2,3,5,7 */
  CHECK(datamunge_algorithms_baillie_psw(18446744073709551557ULL));
  CHECK(!datamunge_algorithms_baillie_psw(UINT64_MAX));
  CHECK(!datamunge_algorithms_strong_lucas_probable_prime(UINT64_MAX));
  CHECK(datamunge_algorithms_lucas_probable_prime(323)); /* Lucas pseudoprime 17 * 19 */
  CHECK(!datamunge_algorithms_strong_lucas_probable_prime(323));
  return check_finish();
}
