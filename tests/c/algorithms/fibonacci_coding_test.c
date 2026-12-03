/** @file fibonacci_coding_test.c
 *  @brief C tests for datamunge/algorithms/fibonacci_coding.h. */
#include <datamunge/algorithms/fibonacci_coding.h>

#include "../check.h"

int main(void) {
  uint64_t w = 0;
  CHECK_OK(datamunge_algorithms_fibonacci_coding_weight(0, &w));
  CHECK(w == 1);
  CHECK_OK(datamunge_algorithms_fibonacci_coding_weight(4, &w));
  CHECK(w == 8);
  CHECK_OK(datamunge_algorithms_fibonacci_coding_weight(91, &w));
  CHECK(w == 12200160415121876738ULL);
  CHECK_STATUS(datamunge_algorithms_fibonacci_coding_weight(92, &w), DATAMUNGE_OUT_OF_RANGE);
  CHECK_STR(datamunge_last_error(), "Fibonacci coding weight index must be below92");

  size_t len = 0;
  CHECK_OK(datamunge_algorithms_fibonacci_code_length(1, &len));
  CHECK(len == 2);
  CHECK_OK(datamunge_algorithms_fibonacci_code_length(UINT64_MAX, &len));
  CHECK(len == 93);
  CHECK_STATUS(datamunge_algorithms_fibonacci_code_length(0, &len), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Fibonacci coding requires positive integers");

  uint8_t word[DATAMUNGE_ALGORITHMS_FIBONACCI_MAX_CODE_LENGTH];
  CHECK_OK(datamunge_algorithms_fibonacci_encode_value(4, word, &len)); /* 4 = 1 + 3 -> 1011 */
  CHECK(len == 4 && word[0] == 1 && word[1] == 0 && word[2] == 1 && word[3] == 1);

  const uint64_t values[] = {1, 4, 11};
  datamunge_algorithms_FibonacciEncoded e;
  CHECK_OK(datamunge_algorithms_fibonacci_encode_work(values, 3, &e));
  CHECK(e.work.values == 3 && e.work.terminator_bits == 3 && e.work.bit_visits == e.bit_count);
  datamunge_algorithms_FibonacciDecoded d;
  CHECK_OK(datamunge_algorithms_fibonacci_decode_work(e.bits, e.bit_count, &d));
  CHECK(d.value_count == 3 && d.values[0] == 1 && d.values[1] == 4 && d.values[2] == 11);
  datamunge_algorithms_FibonacciDecoded_free(&d);

  datamunge_algorithms_FibonacciTrace t;
  CHECK_OK(datamunge_algorithms_fibonacci_decode_trace(e.bits, e.bit_count, 0, &t));
  CHECK(!t.encoding && t.word_count == 3 && t.captured_entries == e.bit_count + 6);
  CHECK(t.words[1].begin == 2 && t.words[1].end == 6 && t.words[1].delimiter_begin == 4);
  datamunge_algorithms_FibonacciTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_fibonacci_decode_work(e.bits, e.bit_count - 1, &d), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "unfinished Fibonacci codeword");
  datamunge_algorithms_FibonacciEncoded_free(&e);

  CHECK_OK(datamunge_algorithms_fibonacci_encode_trace(values, 3, 0, &t));
  CHECK(t.encoding && t.value_count == 3 && t.word_count == 3 && t.captured_entries == t.bit_count + 6);
  datamunge_algorithms_FibonacciTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_fibonacci_encode_trace(values, 3, 5, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Fibonacci capture limit exceeded");
  const uint64_t bad[] = {1, 0};
  CHECK_STATUS(datamunge_algorithms_fibonacci_encode_work(bad, 2, &e), DATAMUNGE_INVALID_ARGUMENT);

  uint8_t zeros[93] = {0};
  zeros[92] = 1;
  CHECK_STATUS(datamunge_algorithms_fibonacci_decode_work(zeros, 93, &d), DATAMUNGE_OVERFLOW);
  CHECK_STR(datamunge_last_error(), "Fibonacci payload exceeds uint64 coding weights");
  CHECK_OK(datamunge_algorithms_fibonacci_decode_work(NULL, 0, &d));
  CHECK(d.value_count == 0);
  datamunge_algorithms_FibonacciDecoded_free(&d);
  return check_finish();
}
