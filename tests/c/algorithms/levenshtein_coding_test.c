/** @file levenshtein_coding_test.c
 *  @brief C tests for the Levenshtein universal code. */
#include <datamunge/algorithms/levenshtein_coding.h>
#include <datamunge/base/alloc.h>
#include <string.h>
#include "../check.h"

int main(void) {
  /* 0 -> 0, 1 -> 10, 2 -> 1100, 3 -> 1101 */
  const uint64_t v[] = {0, 1, 2, 3, UINT64_MAX};
  uint8_t* bits = NULL;
  size_t n = 0;
  CHECK_OK(datamunge_algorithms_levenshtein_encode(v, 4, &bits, &n));
  const uint8_t expect[] = {0, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1};
  CHECK(n == sizeof expect && memcmp(bits, expect, n) == 0);
  uint64_t back[5];
  CHECK_OK(datamunge_algorithms_levenshtein_decode(bits, n, 4, back));
  CHECK(back[0] == 0 && back[1] == 1 && back[2] == 2 && back[3] == 3);
  CHECK_STATUS(datamunge_algorithms_levenshtein_decode(bits, 3, 3, back), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "truncated Levenshtein codeword");
  CHECK_STATUS(datamunge_algorithms_levenshtein_decode(bits, n, -1, back), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Levenshtein exact nonnegative word count");
  datamunge_free(bits);

  CHECK_OK(datamunge_algorithms_levenshtein_encode(v + 4, 1, &bits, &n));
  CHECK_OK(datamunge_algorithms_levenshtein_decode(bits, n, 1, back));
  CHECK(back[0] == UINT64_MAX);
  datamunge_free(bits);
  const uint8_t deep[] = {1, 1, 1, 1, 1, 1, 0};
  CHECK_STATUS(datamunge_algorithms_levenshtein_decode(deep, 7, 1, back), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Levenshtein unary depth exceeds uint64 domain");

  datamunge_algorithms_LevenshteinCodingTrace t;
  CHECK_OK(datamunge_algorithms_levenshtein_encode_trace(v, 4, 0, &t));
  CHECK(!t.decoding && t.bit_count == 11 && t.word_count == 4 && t.value_count == 4);
  CHECK(t.words[3].unary_ones == 2 && t.words[3].block_count == 2 && t.blocks[t.words[3].block_offset + 1].value == 3);
  CHECK(t.work.unary_bits + t.work.payload_bits == t.work.bit_visits && t.work.payload_bits == 2);
  CHECK(t.captured_entries == 4 + 11 + 4 + 5);
  datamunge_algorithms_LevenshteinCodingTrace_free(&t);
  CHECK(t.bits == NULL);
  CHECK_STATUS(datamunge_algorithms_levenshtein_encode_trace(v, 4, 5, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Levenshtein coding actual capture quota");

  CHECK_OK(datamunge_algorithms_levenshtein_decode_trace(expect, 11, 2, 0, &t));
  CHECK(t.decoding && t.consumed_bits == 3 && t.value_count == 2 && t.values[1] == 1 && t.bit_count == 11);
  datamunge_algorithms_LevenshteinCodingTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_levenshtein_decode_trace(expect, 11, -1, 0, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Levenshtein negative count");
  datamunge_algorithms_LevenshteinCodingTrace_free(NULL);
  return check_finish();
}
