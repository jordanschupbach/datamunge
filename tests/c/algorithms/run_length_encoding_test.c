/** @file run_length_encoding_test.c
 *  @brief The C run-length coder: round trips, comparison counts, spans, fixtures and errors. */
#include <datamunge/algorithms/run_length_encoding.h>
#include <stdint.h>
#include <string.h>

#include "../check.h"

int main(void) {
  datamunge_algorithms_RLERun e, d;
  CHECK_OK(datamunge_algorithms_rle_encode_run(datamunge_text_of("AAABBC"), datamunge_algorithms_RLEOptions_default(), 1, &e));
  CHECK(e.runs_size == 3 && !e.decoding);
  CHECK(e.runs[0].symbol == 'A' && e.runs[0].count == 3 && e.runs[2].symbol == 'C' && e.runs[2].count == 1);
  /* 4 tests for AAA+B boundary, 3 for BB+C, 1 for C at the end. */
  CHECK(e.comparisons == 8 && e.steps_size == 3 && e.steps[0].comparisons == 4 && e.steps[2].comparisons == 1);
  CHECK(e.steps[1].begin == 3 && e.steps[1].end == 5);
  CHECK_STR(e.text, "AAABBC");
  CHECK_OK(datamunge_algorithms_rle_decode_run(e.runs, e.runs_size, datamunge_algorithms_RLEOptions_default(), 1, &d));
  CHECK(d.decoding && d.text_size == 6 && d.emitted_bytes == 6 && d.comparisons == 0);
  CHECK_STR(d.text, "AAABBC");
  CHECK(d.steps_size == 3 && d.steps[2].begin == 5 && d.steps[2].end == 6);
  datamunge_algorithms_RLERun_free(&e);
  datamunge_algorithms_RLERun_free(&d);
  datamunge_algorithms_RLERun_free(NULL);

  /* Embedded NUL bytes and empty input. */
  CHECK_OK(datamunge_algorithms_rle_encode_run(datamunge_text_n("\0\0a", 3), datamunge_algorithms_RLEOptions_default(), 0, &e));
  CHECK(e.runs_size == 2 && e.runs[0].symbol == 0 && e.runs[0].count == 2 && e.steps == NULL);
  datamunge_algorithms_RLERun_free(&e);
  CHECK_OK(datamunge_algorithms_rle_encode_run(datamunge_text_n(NULL, 0), datamunge_algorithms_RLEOptions_default(), 1, &e));
  CHECK(e.runs_size == 0 && e.text_size == 0 && e.comparisons == 0);
  datamunge_algorithms_RLERun_free(&e);
  const datamunge_algorithms_Run zero_run[1] = {{'z', 0}};
  CHECK_OK(datamunge_algorithms_rle_decode_run(zero_run, 1, datamunge_algorithms_RLEOptions_default(), 0, &d));
  CHECK(d.text_size == 0 && d.runs_size == 1);
  datamunge_algorithms_RLERun_free(&d);

  char pat[7];
  CHECK_OK(datamunge_algorithms_rle_example_pattern(5, 1, 0, pat));
  CHECK(memcmp(pat, "ABABA", 5) == 0);
  CHECK_OK(datamunge_algorithms_rle_example_pattern(3, 0, 0, pat));
  CHECK(memcmp(pat, "AAA", 3) == 0);

  /* Errors. */
  datamunge_algorithms_RLEOptions o = {3, 0, 0};
  CHECK_STATUS(datamunge_algorithms_rle_encode_run(datamunge_text_of("abcd"), o, 0, &e), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "RLE: source policy");
  o.max_bytes = 0;
  o.max_runs = 2;
  CHECK_STATUS(datamunge_algorithms_rle_encode_run(datamunge_text_of("abc"), o, 0, &e), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "RLE: run policy");
  o.max_runs = 0;
  o.max_trace_entries = 1;
  CHECK_STATUS(datamunge_algorithms_rle_encode_run(datamunge_text_of("ab"), o, 1, &e), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "RLE: history policy");
  const datamunge_algorithms_Run big[2] = {{'a', SIZE_MAX}, {'b', 1}};
  CHECK_STATUS(datamunge_algorithms_rle_decode_run(big, 2, o, 0, &d), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "RLE: decoded byte policy");
  const datamunge_algorithms_Run wrap[2] = {{'a', 5}, {'b', SIZE_MAX}};
  datamunge_algorithms_RLEOptions none = {0, 0, 0};
  CHECK_STATUS(datamunge_algorithms_rle_decode_run(wrap, 2, none, 0, &d), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "RLE: decoded count capacity");
  CHECK_STATUS(datamunge_algorithms_rle_example_pattern(11, 0, 10, NULL), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "RLE: fixture policy");
  return check_finish();
}
