/** @file sorted_search_test.c
 *  @brief C tests for Fibonacci search and Eytzinger layouts. */
#include <datamunge/algorithms/sorted_search.h>
#include <stdint.h>
#include "../check.h"

int main(void) {
  datamunge_algorithms_FibonacciSearchSchedule s;
  CHECK_OK(datamunge_algorithms_fibonacci_search_schedule(10, &s));
  CHECK(s.length == 10 && s.small == 5 && s.middle == 8 && s.large == 13 && s.growth_steps == 5);
  CHECK_OK(datamunge_algorithms_fibonacci_search_schedule(0, &s));
  CHECK(s.large == 0 && s.middle == 0);
  CHECK_STATUS(datamunge_algorithms_fibonacci_search_schedule(SIZE_MAX, &s), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Fibonacci search positions exceed signed index domain");

  const int a[10] = {1, 3, 5, 7, 9, 11, 13, 15, 17, 19};
  datamunge_algorithms_FibonacciSearchOutcome o;
  for (int k = 0; k < 10; ++k) {
    CHECK_OK(datamunge_algorithms_fibonacci_search_work(a, 10, a[k], &o));
    CHECK(o.result.found && o.result.index == k);
  }
  CHECK_OK(datamunge_algorithms_fibonacci_search_work(a, 10, 4, &o));
  CHECK(!o.result.found && o.result.index == -1 && o.result.probes > 0);
  CHECK_OK(datamunge_algorithms_fibonacci_search_work(NULL, 0, 4, &o));
  CHECK(!o.result.found && o.result.probes == 0);

  datamunge_algorithms_FibonacciSearchTrace t;
  CHECK_OK(datamunge_algorithms_fibonacci_search_trace(a, 10, 15, 0, &t));
  CHECK(t.key == 15 && t.outcome.result.index == 7 && t.probe_count == t.outcome.result.probes);
  CHECK(t.captured_entries == t.probe_count && t.probes[0].index == 4 && t.probes[0].decision == 1);
  CHECK(t.probes[t.probe_count - 1].decision == 0);
  datamunge_algorithms_FibonacciSearchTrace_free(&t);
  CHECK(t.probes == NULL);
  CHECK_STATUS(datamunge_algorithms_fibonacci_search_trace(a, 10, 15, 1, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Fibonacci search capture limit exceeded");

  int lay[10];
  CHECK_OK(datamunge_algorithms_eytzinger_layout(a, 10, lay));
  /* in-order traversal of the complete tree of 10 nodes */
  const int expect[10] = {13, 7, 17, 3, 11, 15, 19, 1, 5, 9};
  int same = 1;
  for (int i = 0; i < 10; ++i) same &= lay[i] == expect[i];
  CHECK(same);
  datamunge_algorithms_SearchResult r;
  CHECK_OK(datamunge_algorithms_eytzinger_search(lay, 10, 9, &r));
  CHECK(r.found && r.index == 9 && r.probes == 4);
  CHECK_OK(datamunge_algorithms_eytzinger_search(lay, 10, 8, &r));
  CHECK(!r.found && r.index == -1);

  datamunge_algorithms_EytzingerLayoutTrace lt;
  CHECK_OK(datamunge_algorithms_eytzinger_layout_trace(a, 10, 10, &lt));
  CHECK(lt.size == 10 && lt.captured_entries == 10 && lt.placements[0].layout_index == 7 && lt.layout[0] == 13);
  CHECK(lt.placements[9].sorted_index == 9 && lt.placements[9].value == 19);
  datamunge_algorithms_EytzingerLayoutTrace_free(&lt);
  CHECK_STATUS(datamunge_algorithms_eytzinger_layout_trace(a, 10, 9, &lt), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Eytzinger optional capture exceeds record limit");

  datamunge_algorithms_EytzingerSearchTrace st;
  CHECK_OK(datamunge_algorithms_eytzinger_search_trace(lay, 10, 9, 0, &st));
  CHECK(st.probe_count == 4 && st.probes[0].direction == -1 && st.probes[0].next_index == 1);
  CHECK(st.probes[3].direction == 0 && st.probes[3].next_index == -1 && st.layout_size == 10);
  datamunge_algorithms_EytzingerSearchTrace_free(&st);
  CHECK_STATUS(datamunge_algorithms_eytzinger_search_trace(lay, 10, 9, 2, &st), DATAMUNGE_LENGTH_ERROR);
  datamunge_algorithms_EytzingerSearchTrace_free(NULL);
  datamunge_algorithms_EytzingerLayoutTrace_free(NULL);
  datamunge_algorithms_FibonacciSearchTrace_free(NULL);
  return check_finish();
}
