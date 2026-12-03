/** @file elias_gamma_test.c
 *  @brief The C Elias gamma kernels: lengths, summaries, round trips, spans, work and errors. */
#include <datamunge/algorithms/elias_gamma.h>
#include <datamunge/base/alloc.h>
#include <string.h>

#include "../check.h"

int main(void) {
  size_t len = 0;
  CHECK_OK(datamunge_algorithms_elias_gamma_code_length(1, &len));
  CHECK(len == 1);
  CHECK_OK(datamunge_algorithms_elias_gamma_code_length(UINT64_MAX, &len));
  CHECK(len == 127);
  CHECK_STATUS(datamunge_algorithms_elias_gamma_code_length(0, &len), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "gamma coding requires positive integers");

  const uint64_t v[4] = {1, 2, 5, 17};
  datamunge_algorithms_GammaSizeSummary s;
  CHECK_OK(datamunge_algorithms_elias_gamma_size_summary(v, 4, &s));
  CHECK(s.values == 4 && s.maximum == 17 && s.gamma_bits == 1 + 3 + 5 + 9 && s.fixed_width == 5 && s.fixed_bits == 20);

  char* bits = NULL;
  size_t n = 0;
  datamunge_algorithms_GammaWork w;
  CHECK_OK(datamunge_algorithms_elias_gamma_encode(v, 4, &bits, &n, &w));
  CHECK(n == 18 && strcmp(bits, "1010001010000110001") != 0 && strcmp(bits, "101000101000010001") == 0);
  CHECK(w.values == 4 && w.zero_prefix_bits == 7 && w.payload_bits == 11 && w.bit_visits == 18);

  uint64_t* out = NULL;
  size_t count = 0;
  CHECK_OK(datamunge_algorithms_elias_gamma_decode(datamunge_text_n(bits, n), &out, &count, &w));
  CHECK(count == 4 && out[0] == 1 && out[1] == 2 && out[2] == 5 && out[3] == 17 && w.bit_visits == 18);
  datamunge_free(out);

  datamunge_algorithms_GammaTrace t;
  CHECK_OK(datamunge_algorithms_elias_gamma_encode_trace(v, 4, 0, &t));
  CHECK(t.encoding && t.word_count == 4 && t.captured_entries == 18 + 8 && strcmp(t.bits, bits) == 0);
  CHECK(t.words[3].value == 17 && t.words[3].begin == 9 && t.words[3].payload_begin == 13 && t.words[3].end == 18);
  datamunge_algorithms_GammaTrace_free(&t);
  CHECK(t.bits == NULL);
  CHECK_OK(datamunge_algorithms_elias_gamma_decode_trace(datamunge_text_n(bits, n), 0, &t));
  CHECK(!t.encoding && t.value_count == 4 && t.values[2] == 5 && t.words[2].begin == 4 && t.captured_entries == 26);
  datamunge_algorithms_GammaTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_elias_gamma_encode_trace(v, 4, 25, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "gamma capture limit exceeded");
  CHECK_STATUS(datamunge_algorithms_elias_gamma_decode_trace(datamunge_text_n(bits, n), 25, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK(t.values == NULL);
  datamunge_free(bits);

  CHECK_STATUS(datamunge_algorithms_elias_gamma_decode(datamunge_text_of("0012"), &out, &count, &w), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "gamma bit string must contain only zero and one");
  CHECK_STATUS(datamunge_algorithms_elias_gamma_decode(datamunge_text_of("000"), &out, &count, &w), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "truncated gamma zero prefix");
  CHECK_STATUS(datamunge_algorithms_elias_gamma_decode(datamunge_text_of("0010"), &out, &count, &w), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "truncated gamma binary payload");
  char zeros[70];
  memset(zeros, '0', sizeof zeros);
  CHECK_STATUS(datamunge_algorithms_elias_gamma_decode(datamunge_text_n(zeros, 70), &out, &count, &w), DATAMUNGE_OVERFLOW);
  CHECK(out == NULL && count == 0);
  const uint64_t z[2] = {3, 0};
  CHECK_STATUS(datamunge_algorithms_elias_gamma_encode(z, 2, &bits, &n, &w), DATAMUNGE_INVALID_ARGUMENT);
  CHECK(bits == NULL);
  CHECK_OK(datamunge_algorithms_elias_gamma_decode(datamunge_text_n("", 0), &out, &count, NULL));
  CHECK(count == 0);
  datamunge_free(out);
  return check_finish();
}
