/** @file truncated_binary_test.c
 *  @brief The C truncated binary code: codeword widths, round trips and stream errors. */
#include <datamunge/algorithms/truncated_binary.h>
#include <datamunge/base/alloc.h>
#include <stdint.h>

#include "../check.h"

int main(void) {
  unsigned char w[64];
  size_t width = 0;
  /* n = 5: k = 2, u = 3; 0..2 use two bits, 3 -> 110, 4 -> 111. */
  CHECK_OK(datamunge_algorithms_truncated_binary_encode_value(0, 5, w, &width));
  CHECK(width == 2 && w[0] == 0 && w[1] == 0);
  CHECK_OK(datamunge_algorithms_truncated_binary_encode_value(4, 5, w, &width));
  CHECK(width == 3 && w[0] == 1 && w[1] == 1 && w[2] == 1);
  CHECK_OK(datamunge_algorithms_truncated_binary_encode_value(0, 1, w, &width));
  CHECK(width == 0);
  /* n = 2^64 - 1: 63/64-bit codewords. */
  CHECK_OK(datamunge_algorithms_truncated_binary_encode_value(UINT64_MAX - 1, UINT64_MAX, w, &width));
  CHECK(width == 64);
  CHECK_STATUS(datamunge_algorithms_truncated_binary_encode_value(5, 5, w, &width), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "truncated binary: invalid symbol/alphabet");

  const uint64_t values[] = {0, 4, 2, 3};
  unsigned char* bits = NULL;
  size_t nbits = 0;
  CHECK_OK(datamunge_algorithms_truncated_binary_encode(values, 4, 5, &bits, &nbits));
  CHECK(nbits == 2 + 3 + 2 + 3);
  uint64_t back[4] = {0};
  CHECK_OK(datamunge_algorithms_truncated_binary_decode(bits, nbits, 5, 4, back));
  CHECK(back[0] == 0 && back[1] == 4 && back[2] == 2 && back[3] == 3);
  CHECK_STATUS(datamunge_algorithms_truncated_binary_decode(bits, nbits - 1, 5, 4, back), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "truncated stream");
  CHECK_STATUS(datamunge_algorithms_truncated_binary_decode(bits, nbits, 5, 3, back), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "trailing bits");
  datamunge_free(bits);

  CHECK_STATUS(datamunge_algorithms_truncated_binary_encode(values, 4, 0, &bits, &nbits), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "zero alphabet");
  CHECK_STATUS(datamunge_algorithms_truncated_binary_decode(NULL, 0, 5, -1, back), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "invalid alphabet/count");
  CHECK_STATUS(datamunge_algorithms_truncated_binary_decode(NULL, 0, 5, 1000001, back), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "decode count limit");
  CHECK_OK(datamunge_algorithms_truncated_binary_decode(NULL, 0, 1, 3, back));
  CHECK(back[0] == 0 && back[2] == 0);
  return check_finish();
}
