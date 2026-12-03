/** @file nagle_test.c
 *  @brief C tests for the Nagle sender simulation. */
#include <datamunge/algorithms/nagle.h>

#include "../check.h"

int main(void) {
  datamunge_algorithms_NagleEvent e[9];
  CHECK(datamunge_algorithms_nagle_demo_events(true, e) == 9);
  CHECK(datamunge_algorithms_nagle_demo_events(false, e) == 7);
  datamunge_algorithms_NagleAnalysis a;
  CHECK_OK(datamunge_algorithms_nagle_analyze(e, 7, 1460, true, &a));
  /* first write goes out alone; the next three coalesce until the ACK releases 300 */
  CHECK(a.packet_count == 2 && a.packets[0] == 100 && a.packets[1] == 300);
  CHECK(a.written == 600 && a.sent == 400 && a.buffered == 200 && a.unacked == 300 && a.acknowledged == 100);
  CHECK(a.partial_packets == 2 && a.full_packets == 0);
  datamunge_algorithms_NagleAnalysis_free(&a);
  CHECK(a.packets == NULL);
  CHECK_OK(datamunge_algorithms_nagle_analyze(e, 7, 1460, false, &a));
  CHECK(a.packet_count == 6 && a.buffered == 0);
  datamunge_algorithms_NagleAnalysis_free(&a);
  CHECK_OK(datamunge_algorithms_nagle_analyze(e, 1, 30, false, &a));
  CHECK(a.packet_count == 4 && a.full_packets == 3 && a.packets[3] == 10);
  datamunge_algorithms_NagleAnalysis_free(&a);

  datamunge_algorithms_NagleTrace t;
  datamunge_algorithms_nagle_demo_events(true, e);
  CHECK_OK(datamunge_algorithms_nagle_trace(e, 9, 1460, true, 0, &t));
  CHECK(t.step_count == 9 && t.result.buffered == 0 && t.result.unacked == 0);
  CHECK(t.emissions[0].reason == 1 && t.emissions[1].reason == 2 && t.emissions[1].event == 4);
  CHECK(t.captured_entries == 2 + 18 + 2 * t.result.packet_count);
  CHECK(t.steps[4].ack_applied == 100 && t.steps[4].packet_count == 1);
  datamunge_algorithms_NagleTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_nagle_trace(e, 9, 1460, true, 20, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Nagle: packet capture quota exceeded");
  CHECK_STATUS(datamunge_algorithms_nagle_trace(e, 9, 1460, true, 19, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Nagle: capture quota exceeded");

  CHECK_STATUS(datamunge_algorithms_nagle_analyze(e, 9, 0, true, &a), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Nagle: positive MSS required");
  e[0].type = 5;
  CHECK_STATUS(datamunge_algorithms_nagle_analyze(e, 9, 10, true, &a), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "Nagle: invalid event");
  uint64_t h;
  CHECK_OK(datamunge_algorithms_nagle_header_bytes(3, 40, &h));
  CHECK(h == 120);
  CHECK_STATUS(datamunge_algorithms_nagle_header_bytes(3, UINT64_MAX / 2, &h), DATAMUNGE_OVERFLOW);
  return check_finish();
}
