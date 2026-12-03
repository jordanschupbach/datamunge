/** @file unary_coding_test.c
 *  @brief The C unary code: words, budgets, round trips and stream errors. */
#include <datamunge/algorithms/unary_coding.h>
#include <datamunge/base/alloc.h>
#include <stdint.h>

#include "../check.h"

int main(void) {
  unsigned char w[8];
  size_t width = 0;
  CHECK_OK(datamunge_algorithms_unary_encode_value(3, 0, w, &width));
  CHECK(width == 4 && w[0] == 1 && w[2] == 1 && w[3] == 0);
  CHECK_OK(datamunge_algorithms_unary_encode_value(0, 999999, NULL, &width));
  CHECK(width == 1);
  CHECK_STATUS(datamunge_algorithms_unary_encode_value(1, 999999, NULL, &width), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "unary bit limit");
  CHECK_STATUS(datamunge_algorithms_unary_encode_value(UINT64_MAX, 0, NULL, &width), DATAMUNGE_LENGTH_ERROR);

  const uint64_t values[] = {0, 1, 3};
  unsigned char* bits = NULL;
  size_t n = 0;
  CHECK_OK(datamunge_algorithms_unary_encode(values, 3, &bits, &n));
  CHECK(n == 1 + 2 + 4 && bits[0] == 0 && bits[1] == 1 && bits[2] == 0);
  uint64_t back[3] = {9, 9, 9};
  CHECK_OK(datamunge_algorithms_unary_decode(bits, n, 3, back));
  CHECK(back[0] == 0 && back[1] == 1 && back[2] == 3);
  CHECK_STATUS(datamunge_algorithms_unary_decode(bits, n, 2, back), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "trailing unary bits");
  CHECK_STATUS(datamunge_algorithms_unary_decode(bits, n - 1, 3, back), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "missing unary delimiter");
  datamunge_free(bits);
  CHECK_OK(datamunge_algorithms_unary_encode(NULL, 0, &bits, &n));
  CHECK(bits == NULL && n == 0);
  CHECK_STATUS(datamunge_algorithms_unary_decode(NULL, 0, -1, back), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "negative unary count");
  CHECK_STATUS(datamunge_algorithms_unary_decode(NULL, 0, 1000001, back), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "unary limit");
  return check_finish();
}
