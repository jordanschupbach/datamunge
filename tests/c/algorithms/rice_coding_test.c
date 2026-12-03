/** @file rice_coding_test.c
 *  @brief C tests for rice_coding.h. */
#include "../check.h"
#include <datamunge/algorithms/rice_coding.h>
#include <datamunge/base/alloc.h>

int main(void) {
  datamunge_algorithms_GolombTrace t;
  datamunge_algorithms_RiceLengthRow* rows = NULL;
  size_t n = 0;
  const uint64_t v[] = {8, 0, 5};
  const unsigned char bits[] = {1, 1, 0, 0, 0};
  /* 8 with k=2: q=2 -> 110, r=0 -> 00 */
  CHECK_OK(datamunge_algorithms_rice_encode_trace(v, 1, 2, 1000, &t));
  CHECK(t.bit_count == 5 && t.word_count == 1);
  CHECK(t.words[0].quotient == 2 && t.words[0].remainder == 0 && t.words[0].end == 5);
  CHECK(t.bits[0] == 1 && t.bits[1] == 1 && t.bits[2] == 0 && t.bits[3] == 0 && t.bits[4] == 0);
  CHECK(t.unary_bits == 3 && t.remainder_bits == 2);
  datamunge_algorithms_GolombTrace_free(&t);

  CHECK_OK(datamunge_algorithms_rice_decode_trace(bits, 5, 2, 1, 0, &t));
  CHECK(t.word_count == 1 && t.words[0].value == 8);
  datamunge_algorithms_GolombTrace_free(&t);

  CHECK_STATUS(datamunge_algorithms_rice_encode_trace(v, 3, 2, 4, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Rice: emitted bit policy");
  CHECK_STATUS(datamunge_algorithms_rice_encode_trace(v, 0, 31, 0, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_algorithms_rice_decode_trace(bits, 5, 2, 1, 4, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Rice: complete input bit policy");
  CHECK_STATUS(datamunge_algorithms_rice_decode_trace(bits, 5, 2, 2, 0, &t), DATAMUNGE_INVALID_ARGUMENT);

  CHECK_OK(datamunge_algorithms_rice_length_study(0, 0, 8, 0, &rows, &n));
  CHECK(n == 1 && rows[0].mean_bits == 1.0 && rows[0].normalization == 1.0 && rows[0].emitted_bits == 1);
  datamunge_free(rows);
  CHECK_OK(datamunge_algorithms_rice_length_study(3, 299, 8, 1000000, &rows, &n));
  CHECK(n == 4 && rows[3].k == 3 && rows[3].parameter == 8);
  CHECK(rows[0].mean_bits > rows[3].mean_bits);
  datamunge_free(rows);
  CHECK_STATUS(datamunge_algorithms_rice_length_study(2, 10, 0.0, 0, &rows, &n), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Rice: half-life");
  CHECK_STATUS(datamunge_algorithms_rice_length_study(2, 1000001, 8, 0, &rows, &n), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Rice: support policy");
  return check_finish();
}
