/** @file double_dabble_test.c
 *  @brief The C double dabble kernels: digits, text, stages, work, BCD decoding and errors. */
#include <datamunge/algorithms/double_dabble.h>
#include <stdint.h>

#include "../check.h"

int main(void) {
  size_t cap = 0;
  CHECK_OK(datamunge_algorithms_double_dabble_capacity(64, &cap));
  CHECK(cap == 20);
  CHECK_OK(datamunge_algorithms_double_dabble_capacity(0, &cap));
  CHECK(cap == 1);
  CHECK_STATUS(datamunge_algorithms_double_dabble_capacity(65, &cap), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Double Dabble width must be in [0,64]");

  int digits[DATAMUNGE_ALGORITHMS_DOUBLE_DABBLE_MAX_DIGITS];
  size_t n = 0;
  CHECK_OK(datamunge_algorithms_double_dabble(243, 8, digits, &n));
  CHECK(n == 3 && digits[0] == 2 && digits[1] == 4 && digits[2] == 3);
  CHECK_OK(datamunge_algorithms_double_dabble(0x1FF, 8, digits, &n)); /* only the low 8 bits */
  CHECK(n == 3 && digits[0] == 2 && digits[1] == 5 && digits[2] == 5);
  char text[DATAMUNGE_ALGORITHMS_DOUBLE_DABBLE_MAX_DIGITS + 1];
  CHECK_OK(datamunge_algorithms_double_dabble_string(UINT64_MAX, 64, text, &n));
  CHECK(n == 20);
  CHECK_STR(text, "18446744073709551615");
  CHECK_OK(datamunge_algorithms_double_dabble_string(77, 0, text, &n));
  CHECK_STR(text, "0");

  datamunge_algorithms_DoubleDabbleTrace t;
  CHECK_OK(datamunge_algorithms_double_dabble_trace(243, 8, &t));
  CHECK(t.step_count == 8 && t.capacity == 3 && t.steps[0].bit_index == 7 && t.steps[7].prefix == 243);
  CHECK(t.steps[7].after[0] == 2 && t.steps[7].after[1] == 4 && t.steps[7].after[2] == 3);
  CHECK(t.work.digit_checks == 24 && t.work.nibble_shifts == 24 && t.work.bits_processed == 8);
  datamunge_algorithms_DoubleDabbleTrace_free(&t);
  CHECK(t.steps == NULL);
  datamunge_algorithms_DoubleDabbleWork w;
  CHECK_OK(datamunge_algorithms_double_dabble_work(243, 8, &w));
  CHECK(w.add3_corrections > 0 && w.digit_checks == 24);

  uint64_t v = 0;
  const int d[3] = {2, 4, 3};
  CHECK_OK(datamunge_algorithms_bcd_to_uint64(d, 3, &v));
  CHECK(v == 243);
  const int bad[1] = {10};
  CHECK_STATUS(datamunge_algorithms_bcd_to_uint64(bad, 1, &v), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_algorithms_bcd_to_uint64(d, 0, &v), DATAMUNGE_INVALID_ARGUMENT);
  const int big[20] = {1, 8, 4, 4, 6, 7, 4, 4, 0, 7, 3, 7, 0, 9, 5, 5, 1, 6, 1, 6};
  CHECK_STATUS(datamunge_algorithms_bcd_to_uint64(big, 20, &v), DATAMUNGE_OVERFLOW);
  CHECK_STR(datamunge_last_error(), "BCD value exceeds uint64_t");
  return check_finish();
}
