/** @file exp_golomb_test.c
 *  @brief The C Exp-Golomb kernels: lengths, sizes, round trips, append, spans, work and errors. */
#include <datamunge/algorithms/exp_golomb.h>
#include <datamunge/base/alloc.h>
#include <string.h>

#include "../check.h"

int main(void) {
  size_t len = 0;
  CHECK_OK(datamunge_algorithms_exp_golomb_code_length(0, 0, &len));
  CHECK(len == 1);
  CHECK_OK(datamunge_algorithms_exp_golomb_code_length(UINT64_MAX, 0, &len));
  CHECK(len == 129);
  CHECK_OK(datamunge_algorithms_exp_golomb_code_length(5, 2, &len));
  CHECK(len == 5);
  CHECK_STATUS(datamunge_algorithms_exp_golomb_code_length(1, 64, &len), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Exp-Golomb order must be in [0,63]");

  const uint64_t v[4] = {0, 1, 2, 3};
  datamunge_algorithms_ExpGolombSize s;
  CHECK_OK(datamunge_algorithms_exp_golomb_size(v, 4, 0, &s));
  CHECK(s.bits == 1 + 3 + 3 + 5 && s.maximum == 3 && s.fixed_width == 2 && s.fixed_bits == 8 && s.order == 0);

  unsigned char* bits = NULL;
  size_t n = 0;
  datamunge_algorithms_ExpGolombWork w;
  CHECK_OK(datamunge_algorithms_exp_golomb_encode(v, 4, 0, &bits, &n, &w));
  char* text = NULL;
  CHECK_OK(datamunge_algorithms_exp_golomb_bit_string(bits, n, &text));
  CHECK(n == 12 && strcmp(text, "101001100100") == 0);
  datamunge_free(text);
  CHECK(w.values == 4 && w.zero_prefix_bits == 4 && w.quotient_bits == 8 && w.suffix_bits == 0 && w.bit_visits == 12);

  uint64_t* out = NULL;
  size_t count = 0, consumed = 0;
  CHECK_OK(datamunge_algorithms_exp_golomb_decode(bits, n, 3, 0, &out, &count, &consumed, &w));
  CHECK(count == 3 && out[2] == 2 && consumed == 7 && w.values == 3);
  datamunge_free(out);

  datamunge_algorithms_ExpGolombTrace t;
  CHECK_OK(datamunge_algorithms_exp_golomb_encode_trace(v, 4, 0, 0, &t));
  CHECK(t.word_count == 4 && t.captured_entries == 20 && t.consumed_bits == 12 && t.words[3].begin == 7 && t.words[3].payload_begin == 9);
  datamunge_algorithms_ExpGolombTrace_free(&t);
  CHECK(t.bits == NULL);
  CHECK_OK(datamunge_algorithms_exp_golomb_decode_trace(bits, n, 10, 0, 0, &t));
  CHECK(t.value_count == 4 && t.values[3] == 3 && t.words[3].end == 12 && t.captured_entries == 20);
  datamunge_algorithms_ExpGolombTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_exp_golomb_decode_trace(bits, n, 10, 0, 19, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Exp-Golomb capture limit");
  datamunge_free(bits);

  unsigned char word[DATAMUNGE_ALGORITHMS_EXP_GOLOMB_MAX_WORD_BITS];
  CHECK_OK(datamunge_algorithms_exp_golomb_append(UINT64_MAX, 63, 10, word, &len, &w));
  CHECK(len == 66 && word[0] == 0 && word[1] == 1 && word[2] == 0 && w.suffix_bits == 63);
  CHECK_STATUS(datamunge_algorithms_exp_golomb_append(1, 0, (size_t)PTRDIFF_MAX, word, &len, &w), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Exp-Golomb append limit");

  const unsigned char trunc[3] = {0, 0, 1};
  CHECK_STATUS(datamunge_algorithms_exp_golomb_decode(trunc, 3, 1, 0, &out, &count, &consumed, &w), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "incomplete Exp-Golomb quotient or suffix");
  CHECK_STATUS(datamunge_algorithms_exp_golomb_decode(trunc, 2, 1, 0, &out, &count, &consumed, &w), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "incomplete Exp-Golomb zero run");
  CHECK_STATUS(datamunge_algorithms_exp_golomb_decode(trunc, 3, -1, 0, &out, &count, &consumed, &w), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Exp-Golomb count must be nonnegative");
  unsigned char zeros[70];
  memset(zeros, 0, sizeof zeros);
  CHECK_STATUS(datamunge_algorithms_exp_golomb_decode(zeros, 70, 1, 0, &out, &count, &consumed, &w), DATAMUNGE_OVERFLOW);
  CHECK(out == NULL && count == 0);
  return check_finish();
}
