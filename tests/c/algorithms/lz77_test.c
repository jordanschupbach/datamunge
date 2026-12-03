/* C tests for datamunge/algorithms/lz77.h. */
#include "../check.h"

#include <datamunge/algorithms/lz77.h>
#include <stdint.h>
#include <string.h>

int main(void) {
  datamunge_algorithms_LZ77EncodeAnalysis e;
  CHECK_OK(datamunge_algorithms_lz77_encode_analyze("aaaa", 4, 4096, 255, &e));
  CHECK(e.token_count == 2);
  CHECK(e.tokens[0].offset == 0 && e.tokens[0].length == 0 && e.tokens[0].next == 'a' && e.tokens[0].literal);
  CHECK(e.tokens[1].offset == 1 && e.tokens[1].length == 3 && !e.tokens[1].literal);
  CHECK(e.work.emissions == 2 && e.work.candidates == 1);

  datamunge_algorithms_LZ77DecodeAnalysis d;
  CHECK_OK(datamunge_algorithms_lz77_decode_analyze(e.tokens, e.token_count, 0, &d));
  CHECK(d.size == 4 && memcmp(d.data, "aaaa", 4) == 0 && d.overlapping_reads == 2 && d.copied == 3 && d.literals == 1);
  datamunge_algorithms_LZ77DecodeAnalysis_free(&d);
  CHECK_STATUS(datamunge_algorithms_lz77_decode_analyze(e.tokens, e.token_count, 3, &d), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "LZ77: complete decoded output limit");
  datamunge_algorithms_LZ77EncodeAnalysis_free(&e);

  /* Round trip of the demo text, with embedded NUL handling. */
  const char* demo = datamunge_algorithms_lz77_demo_text();
  CHECK_OK(datamunge_algorithms_lz77_encode_analyze(demo, strlen(demo), 64, 32, &e));
  CHECK_OK(datamunge_algorithms_lz77_decode_analyze(e.tokens, e.token_count, 0, &d));
  CHECK(d.size == strlen(demo) && memcmp(d.data, demo, d.size) == 0);
  datamunge_algorithms_LZ77DecodeAnalysis_free(&d);
  datamunge_algorithms_LZ77EncodeAnalysis_free(&e);
  CHECK_OK(datamunge_algorithms_lz77_encode_analyze("a\0a\0", 4, 8, 8, &e));
  CHECK_OK(datamunge_algorithms_lz77_decode_analyze(e.tokens, e.token_count, 0, &d));
  CHECK(d.size == 4 && memcmp(d.data, "a\0a\0", 4) == 0);
  datamunge_algorithms_LZ77DecodeAnalysis_free(&d);
  datamunge_algorithms_LZ77EncodeAnalysis_free(&e);

  CHECK_STATUS(datamunge_algorithms_lz77_encode_analyze("x", 1, -1, 3, &e), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "LZ77: negative window or match cap");
  const datamunge_algorithms_LZ77Token bad[] = {{1, 1, 'a', true}};
  CHECK_STATUS(datamunge_algorithms_lz77_decode_analyze(bad, 1, 0, &d), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "LZ77: invalid complete token stream");

  datamunge_algorithms_LZ77EncodeTrace t;
  CHECK_OK(datamunge_algorithms_lz77_encode_trace("abab", 4, 8, 8, 0, &t));
  CHECK(t.input_size == 4 && t.emission_count == t.analysis.token_count);
  CHECK(t.comparison_count == t.analysis.work.comparisons && t.candidate_count == t.analysis.work.candidates);
  CHECK(t.captured_entries == 4 + t.comparison_count + t.candidate_count + t.emission_count);
  const size_t exact = t.captured_entries;
  datamunge_algorithms_LZ77EncodeTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_lz77_encode_trace("abab", 4, 8, 8, exact - 1, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "LZ77: encoder trace quota");

  const datamunge_algorithms_LZ77Token ok[] = {{0, 0, 'x', true}, {1, 2, 'y', true}};
  datamunge_algorithms_LZ77DecodeTrace dt;
  CHECK_OK(datamunge_algorithms_lz77_decode_trace(ok, 2, 0, 0, &dt));
  CHECK(dt.byte_count == 4 && dt.captured_entries == 6 && dt.bytes[0].source == SIZE_MAX && dt.bytes[1].source == 0);
  CHECK(dt.analysis.size == 4 && memcmp(dt.analysis.data, "xxxy", 4) == 0);
  datamunge_algorithms_LZ77DecodeTrace_free(&dt);
  CHECK_STATUS(datamunge_algorithms_lz77_decode_trace(ok, 2, 0, 5, &dt), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "LZ77: complete decoder trace quota");
  return check_finish();
}
