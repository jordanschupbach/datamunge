/** @file montgomery_test.c
 *  @brief C tests for Montgomery contexts. */
#include <datamunge/algorithms/montgomery.h>

#include "../check.h"

int main(void) {
  datamunge_algorithms_MontgomeryContext c;
  CHECK_OK(datamunge_algorithms_MontgomeryContext_init(&c, 97));
  CHECK(c.n * (0 - c.nprime) == 1); /* n * n^-1 == 1 mod 2^64 */
  CHECK(c.r == (uint64_t)((((unsigned long long)-1) % 97 + 1) % 97));
  CHECK(datamunge_algorithms_MontgomeryContext_multiply(&c, 50, 60) == 3000 % 97);
  CHECK(datamunge_algorithms_MontgomeryContext_power(&c, 3, 96) == 1); /* Fermat */
  CHECK(datamunge_algorithms_MontgomeryContext_power(&c, 5, 0) == 1);
  uint64_t v;
  CHECK_OK(datamunge_algorithms_MontgomeryContext_reduce(&c, c.r, 1, &v));
  CHECK(v == 1);
  CHECK_STATUS(datamunge_algorithms_MontgomeryContext_reduce(&c, 97, 1, &v), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "MontgomeryContext::reduce: operands must be reduced");
  datamunge_algorithms_MontgomeryReduction red;
  CHECK_OK(datamunge_algorithms_MontgomeryContext_reduce_trace(&c, 10, 20, &red));
  CHECK(red.product_low == 200 && red.product_high == 0);
  datamunge_algorithms_MontgomeryPowerTrace t;
  CHECK_OK(datamunge_algorithms_MontgomeryContext_power_trace(&c, 5, 6, 64, &t));
  CHECK(t.result == 15625 % 97 && t.step_count == 3 && t.reductions == 1 + 3 + 2 + 1);
  CHECK_STATUS(datamunge_algorithms_MontgomeryContext_power_trace(&c, 5, 6, 2, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "MontgomeryContext::power_trace: bit cap exceeded");

  /* large modulus exercises the 129-bit carry path */
  const uint64_t big = UINT64_MAX - 58 + 2; /* odd: 2^64 - 57 */
  CHECK_OK(datamunge_algorithms_MontgomeryContext_init(&c, big));
  CHECK(datamunge_algorithms_MontgomeryContext_multiply(&c, big - 1, big - 1) == 1);
  CHECK(datamunge_algorithms_MontgomeryContext_power(&c, big - 1, 3) == big - 1);

  CHECK_OK(datamunge_algorithms_MontgomeryContext_init(&c, 1));
  CHECK(datamunge_algorithms_MontgomeryContext_power(&c, 7, 9) == 0);
  CHECK_STATUS(datamunge_algorithms_MontgomeryContext_init(&c, 10), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "MontgomeryContext: modulus must be odd and nonzero");
  CHECK_OK(datamunge_algorithms_montgomery_multiply(123456789, 987654321, 1000000007, &v));
  CHECK(v == (uint64_t)(123456789ULL * 987654321ULL % 1000000007ULL));
  CHECK_STATUS(datamunge_algorithms_montgomery_multiply(1, 1, 0, &v), DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
