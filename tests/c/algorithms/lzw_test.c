/* C tests for datamunge/algorithms/lzw.h. */
#include "../check.h"

#include <datamunge/algorithms/lzw.h>
#include <string.h>

int main(void) {
  const char* text = datamunge_algorithms_lzw_classic_text();
  CHECK_STR(text, "TOBEORNOTTOBEORTOBEORNOT");
  datamunge_algorithms_LZWEncodeAnalysis e;
  CHECK_OK(datamunge_algorithms_lzw_encode_analyze(text, strlen(text), &e));
  const int expected[] = {84, 79, 66, 69, 79, 82, 78, 79, 84, 256, 258, 260, 265, 259, 261, 263};
  CHECK(e.code_count == 16);
  int same = 1;
  for (size_t i = 0; i < 16 && i < e.code_count; ++i) same &= e.codes[i] == expected[i];
  CHECK(same);
  CHECK(e.work.input_bytes == 24 && e.work.emissions == 16 && e.work.insertions == 15);

  datamunge_algorithms_LZWDecodeAnalysis d;
  CHECK_OK(datamunge_algorithms_lzw_decode_analyze(e.codes, e.code_count, 0, &d));
  CHECK(d.size == 24 && strcmp(d.data, text) == 0 && d.work.insertions == 15);
  datamunge_algorithms_LZWDecodeAnalysis_free(&d);
  CHECK_STATUS(datamunge_algorithms_lzw_decode_analyze(e.codes, e.code_count, 10, &d), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "LZW: decoded output cap");
  datamunge_algorithms_LZWEncodeAnalysis_free(&e);

  /* Special case: code equal to the next code ("aaa" -> 97, 256). */
  const int special[] = {97, 256};
  CHECK_OK(datamunge_algorithms_lzw_decode_analyze(special, 2, 0, &d));
  CHECK(d.size == 3 && strcmp(d.data, "aaa") == 0 && d.work.special_cases == 1);
  datamunge_algorithms_LZWDecodeAnalysis_free(&d);
  CHECK_OK(datamunge_algorithms_lzw_decode_analyze(NULL, 0, 0, &d));
  CHECK(d.size == 0 && d.work.dictionary_bytes == 0);
  datamunge_algorithms_LZWDecodeAnalysis_free(&d);
  const int bad1[] = {300}, bad2[] = {1, 258};
  CHECK_STATUS(datamunge_algorithms_lzw_decode_analyze(bad1, 1, 0, &d), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "LZW: first code is not a seed byte");
  CHECK_STATUS(datamunge_algorithms_lzw_decode_analyze(bad2, 2, 0, &d), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "LZW: unavailable future dictionary code");

  datamunge_algorithms_LZWEncodeTrace t;
  CHECK_OK(datamunge_algorithms_lzw_encode_trace("aab", 3, 0, &t));
  CHECK(t.step_count == 4 && t.steps[3].flush && t.steps[3].emitted_code == 'b');
  CHECK(t.steps[1].known == false && t.steps[1].learned_code == 256 && strcmp(t.steps[1].candidate, "aa") == 0);
  CHECK(t.captured_entries == 3 + (1 + 0 + 1) + (1 + 1 + 2) + (1 + 1 + 2) + (1 + 1));
  datamunge_algorithms_LZWEncodeTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_lzw_encode_trace("aab", 3, 5, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "LZW: capture quota");

  datamunge_algorithms_LZWDecodeTrace dt;
  CHECK_OK(datamunge_algorithms_lzw_decode_trace(special, 2, 0, 0, &dt));
  CHECK(dt.step_count == 2 && dt.steps[1].special && strcmp(dt.steps[1].entry, "aa") == 0);
  CHECK(dt.steps[1].learned_code == 256 && strcmp(dt.steps[1].learned_entry, "aa") == 0 && dt.steps[0].learned_code == -1);
  CHECK(dt.captured_entries == 2 + (1 + 1 + 0) + (1 + 2 + 2));
  datamunge_algorithms_LZWDecodeTrace_free(&dt);
  return check_finish();
}
