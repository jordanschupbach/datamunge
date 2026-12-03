/** @file ntt_multiplication_test.c
 *  @brief C tests for ntt_multiplication.h. */
#include "../check.h"
#include <datamunge/algorithms/ntt_multiplication.h>
#include <datamunge/base/alloc.h>

int main(void) {
  char* p = NULL;
  size_t n = 0;
  datamunge_algorithms_NTTMultiplicationRun r;
  datamunge_algorithms_NTTMultiplicationOptions o = datamunge_algorithms_ntt_default_options();
  CHECK(o.max_digits == 1000000 && o.max_transform_size == 8388608 && o.max_trace_entries == 1000000);
  CHECK_OK(datamunge_algorithms_ntt_mul("123", 3, "45", 2, &p, &n));
  CHECK_STR(p, "5535");
  CHECK(n == 4);
  datamunge_free(p);
  CHECK_OK(datamunge_algorithms_ntt_mul("99999999999", 11, "99999999999", 11, &p, &n));
  CHECK_STR(p, "9999999999800000000001");
  datamunge_free(p);
  CHECK_OK(datamunge_algorithms_ntt_mul("000", 3, "45", 2, &p, &n));
  CHECK_STR(p, "0");
  datamunge_free(p);

  CHECK_OK(datamunge_algorithms_ntt_multiply_run("0123", 4, "45", 2, &o, &r));
  CHECK_STR(r.product, "5535");
  CHECK_STR(r.first, "123");
  CHECK(r.transform_size == 8 && r.butterflies == 3 * 12 && r.pointwise_products == 8 && r.carry_updates == 8);
  CHECK(r.stage_count == 0 && r.stages == NULL);
  datamunge_algorithms_NTTMultiplicationRun_free(&r);

  CHECK_OK(datamunge_algorithms_ntt_multiply_trace("123", 3, "45", 2, &o, &r));
  CHECK(r.stage_count == 3 * 3 + 4 && r.carry_count == 8 && r.coefficient_count == 8);
  CHECK(r.coefficients[0] == 15 && r.coefficients[1] == 22 && r.coefficients[2] == 13 && r.coefficients[3] == 4);
  CHECK(r.stages[r.stage_count - 1].phase == DATAMUNGE_ALGORITHMS_NTT_SCALE);
  CHECK(r.stages[r.stage_count - 1].values[0] == 15);
  CHECK(r.first_padded[0] == 3 && r.first_padded[2] == 1 && r.first_padded[3] == 0);
  datamunge_algorithms_NTTMultiplicationRun_free(&r);

  CHECK_STATUS(datamunge_algorithms_ntt_mul("", 0, "1", 1, &p, &n), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "NTT: empty decimal");
  CHECK_STATUS(datamunge_algorithms_ntt_mul("1x", 2, "1", 1, &p, &n), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "NTT: nondecimal character");
  o.max_digits = 2;
  CHECK_STATUS(datamunge_algorithms_ntt_multiply_run("123", 3, "1", 1, &o, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "NTT: original digit policy");
  o = datamunge_algorithms_ntt_default_options();
  o.max_trace_entries = 50;
  CHECK_STATUS(datamunge_algorithms_ntt_multiply_trace("123", 3, "45", 2, &o, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "NTT: complete capture geometry");
  return check_finish();
}
