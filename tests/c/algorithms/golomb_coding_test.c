/* C tests for datamunge/algorithms/golomb_coding.h */
#include "../check.h"
#include <datamunge/algorithms/golomb_coding.h>
#include <datamunge/base/alloc.h>
#include <stdint.h>

int main(void) {
  /* M = 5: width 3, cutoff 3; 7 = q1 r2 -> "1" "0" "10"; 9 = q1 r4 -> "1" "0" "111" */
  const uint64_t values[3] = {7, 9, 0};
  const unsigned char expect[] = {1, 0, 1, 0, 1, 0, 1, 1, 1, 0, 0, 0};
  const unsigned char trunc[] = {1, 1};
  unsigned char* bits = NULL;
  uint64_t* out = NULL;
  size_t n = 0, m = 0, i, len = 0;
  int ok = 1, M = 0;
  uint64_t v = 0;
  datamunge_algorithms_GolombTrace t;
  datamunge_algorithms_GolombWord w;
  CHECK(datamunge_algorithms_golomb_width(5) == 3 && datamunge_algorithms_golomb_cutoff(5) == 3);
  CHECK(datamunge_algorithms_golomb_width(1) == 0 && datamunge_algorithms_golomb_payload(2, 5) == 2);
  CHECK_OK(datamunge_algorithms_golomb_encode(values, 3, 5, &bits, &n));
  CHECK(n == sizeof expect);
  for (i = 0; i < n && i < sizeof expect; ++i) ok &= bits[i] == expect[i];
  CHECK(ok);
  CHECK_OK(datamunge_algorithms_golomb_decode(bits, n, 5, 10, &out, &m));
  CHECK(m == 3 && out[0] == 7 && out[1] == 9 && out[2] == 0);
  datamunge_free(out);
  CHECK_OK(datamunge_algorithms_golomb_decode_trace(bits, n, 5, 2, 0, &t));
  CHECK(t.word_count == 2 && t.bit_count == 9 && t.words[1].begin == 4 && t.words[1].remainder_begin == 6);
  CHECK(t.unary_bits == 4 && t.remainder_bits == 5);
  datamunge_algorithms_GolombTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_golomb_decode_trace(bits, n, 5, 3, 2, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Golomb word quota");
  datamunge_free(bits);
  CHECK_OK(datamunge_algorithms_golomb_encode_trace(values, 3, 5, 0, &t));
  CHECK(t.word_count == 3 && t.bit_count == 12 && t.words[2].end == 12 && t.unary_bits == 5);
  datamunge_algorithms_GolombTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_golomb_encode_trace(values, 3, 5, 2, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_OK(datamunge_algorithms_golomb_encode_value(9, 5, 100, &bits, &n, &w));
  CHECK(n == 5 && w.begin == 100 && w.end == 105 && bits[4] == 1);
  datamunge_free(bits);
  CHECK_STATUS(datamunge_algorithms_golomb_encode_value(9, 5, SIZE_MAX - 2, &bits, &n, &w), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Golomb size overflow");
  CHECK_STATUS(datamunge_algorithms_golomb_encode_value(9, 0, 0, &bits, &n, &w), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Golomb M must be positive");
  CHECK_STATUS(datamunge_algorithms_golomb_decode(trunc, 2, 5, 1, &out, &m), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "truncated Golomb word");
  CHECK_STATUS(datamunge_algorithms_golomb_decode(trunc, 2, 5, -1, &out, &m), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_algorithms_golomb_reconstruct(UINT64_MAX / 3, 5, 3, &v), DATAMUNGE_OVERFLOW);
  CHECK_OK(datamunge_algorithms_golomb_code_length(UINT64_MAX, 1 << 30, &len));
  CHECK(len == ((size_t)(UINT64_MAX >> 30)) + 1 + 30);
  CHECK_STATUS(datamunge_algorithms_golomb_code_length(UINT64_MAX, 1, &len), DATAMUNGE_LENGTH_ERROR);
  CHECK_OK(datamunge_algorithms_golomb_rice_parameter(30, &M));
  CHECK(M == 1 << 30);
  CHECK_STATUS(datamunge_algorithms_golomb_rice_parameter(31, &M), DATAMUNGE_INVALID_ARGUMENT);
  return check_finish();
}
