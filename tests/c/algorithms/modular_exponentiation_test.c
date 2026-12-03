/** @file modular_exponentiation_test.c
 *  @brief C tests for exact modular products and powering traces. */
#include <datamunge/algorithms/modular_exponentiation.h>

#include "../check.h"

int main(void) {
  uint64_t r = 0;
  CHECK_OK(datamunge_algorithms_mul_mod(UINT64_MAX, UINT64_MAX, UINT64_MAX - 58, &r));
  CHECK(r == 3364); /* 2^64-1 = m + 58, so the product is 58^2 */
  CHECK_OK(datamunge_algorithms_mod_pow(5, 6, 23, &r));
  CHECK(r == 8);
  CHECK_OK(datamunge_algorithms_mod_pow(7, 0, 13, &r));
  CHECK(r == 1);
  CHECK_OK(datamunge_algorithms_mod_pow(7, 5, 1, &r));
  CHECK(r == 0);
  CHECK_OK(datamunge_algorithms_mod_pow(2, 64, UINT64_MAX, &r));
  CHECK(r == 1);
  CHECK_STATUS(datamunge_algorithms_mul_mod(1, 2, 0, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "mul_mod: modulus must be nonzero");
  CHECK_STATUS(datamunge_algorithms_mod_pow(1, 2, 0, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "mod_pow: modulus must be nonzero");

  datamunge_algorithms_ModPowTrace t;
  CHECK_OK(datamunge_algorithms_mod_pow_trace(5, 6, 23, 64, &t));
  CHECK(t.result == 8 && t.step_count == 3);
  CHECK(t.work.bits == 3 && t.work.squarings == 3 && t.work.accumulator_products == 2 && t.work.products == 5);
  CHECK(!t.steps[0].multiply && t.steps[1].multiply && t.steps[2].multiply);
  CHECK(t.steps[2].accumulator_after == 8);
  CHECK_STATUS(datamunge_algorithms_mod_pow_trace(5, 6, 23, 2, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "mod_pow_trace: complete bit count exceeds cap");
  CHECK_OK(datamunge_algorithms_mod_pow_trace(5, UINT64_MAX, 1, 2, &t));
  CHECK(t.step_count == 0 && t.result == 0);
  CHECK_STATUS(datamunge_algorithms_mod_pow_trace(5, 6, 0, 64, &t), DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
