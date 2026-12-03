/** @file range_coding_test.c
 *  @brief C tests for the static range coder (range_coding.h). */
#include <datamunge/algorithms/range_coding.h>
#include <datamunge/base/alloc.h>

#include "../check.h"

int main(void) {
  const datamunge_algorithms_RangeCodingOptions o = {1000000, 1000000, 65536, 1000000};
  const uint32_t f[] = {5, 0, 2, 1};
  int* msg = NULL;
  size_t n = 0;
  CHECK_OK(datamunge_algorithms_range_frequency_pattern(f, 4, 3, 1000000, &msg, &n));
  CHECK(n == 24 && msg[0] == 0 && msg[5] == 2 && msg[7] == 3 && msg[8] == 0);

  datamunge_algorithms_RangeCodingResult e, d;
  CHECK_OK(datamunge_algorithms_range_encode(msg, n, f, 4, &o, true, &e));
  CHECK(!e.decoding && e.byte_count == e.stream_position && e.byte_count >= 4);
  CHECK(e.cumulative_count == 5 && e.cumulative[4] == 8 && e.step_count == 24);
  CHECK(e.steps[0].unit == 0xffffffffu / 8 && e.shift_total == e.renormalizations);
  CHECK_OK(datamunge_algorithms_range_decode(e.bytes, e.byte_count, f, 4, n, &o, true, &d));
  CHECK(d.decoding && d.symbol_count == n && d.stream_position == e.byte_count);
  int same = 1;
  for (size_t i = 0; i < n; ++i) same &= d.symbols[i] == msg[i];
  CHECK(same && d.final_low == e.final_low && d.final_range == e.final_range);

  /* Truncation is rejected rather than zero-padded. */
  datamunge_algorithms_RangeCodingResult t;
  CHECK_STATUS(datamunge_algorithms_range_decode(e.bytes, 3, f, 4, 0, &o, false, &t), DATAMUNGE_RUNTIME_ERROR);
  CHECK_STR(datamunge_last_error(), "range coding: truncated byte stream");
  CHECK(t.cumulative == NULL);
  datamunge_algorithms_RangeCodingResult_free(&e);
  datamunge_algorithms_RangeCodingResult_free(&d);

  /* Empty message still flushes four bytes. */
  CHECK_OK(datamunge_algorithms_range_encode(NULL, 0, f, 4, &o, false, &e));
  CHECK(e.byte_count == 4 && e.bytes[0] == 0 && e.renormalizations == 0);
  datamunge_algorithms_RangeCodingResult_free(&e);

  const int bad[] = {1};
  CHECK_STATUS(datamunge_algorithms_range_encode(bad, 1, f, 4, &o, false, &e), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "range coding: invalid/zero-frequency symbol");
  const uint32_t big[] = {65536, 1};
  CHECK_STATUS(datamunge_algorithms_range_encode(NULL, 0, big, 2, &o, false, &e), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "range coding: model total exceeds65536");
  const uint32_t zero[] = {0, 0};
  CHECK_STATUS(datamunge_algorithms_range_encode(NULL, 0, zero, 2, &o, false, &e), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "range coding: zero total");
  const datamunge_algorithms_RangeCodingOptions few = {0, 3, 0, 0};
  CHECK_STATUS(datamunge_algorithms_range_encode(NULL, 0, f, 4, &few, false, &e), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "range coding: output byte policy");
  datamunge_free(msg);
  CHECK_STATUS(datamunge_algorithms_range_frequency_pattern(f, 4, 3, 10, &msg, &n), DATAMUNGE_LENGTH_ERROR);
  CHECK(msg == NULL && n == 0);
  return check_finish();
}
