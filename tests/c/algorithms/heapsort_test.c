/* C tests for datamunge/algorithms/heapsort.h */
#include "../check.h"
#include <datamunge/algorithms/heapsort.h>

int main(void) {
  int64_t a[] = {5, -3, 9, 0, 9, INT64_MIN, 2};
  int64_t h[] = {1, 2, 3, 4, 5};
  const int64_t in[] = {3, 1, 2};
  datamunge_algorithms_HeapSortRun r;
  datamunge_algorithms_HeapSortTrace t;
  datamunge_algorithms_HeapSortOptions none = {0, 0};
  datamunge_algorithms_HeapSortOptions small = {2, 0};
  datamunge_algorithms_HeapSortOptions tcap = {0, 12};
  size_t i;
  datamunge_algorithms_heapsort(a, 7);
  for (i = 1; i < 7; ++i) CHECK(a[i - 1] <= a[i]);
  CHECK(a[0] == INT64_MIN && a[6] == 9);
  CHECK(!datamunge_algorithms_is_max_heap(h, 5));
  datamunge_algorithms_build_max_heap(h, 5);
  CHECK(datamunge_algorithms_is_max_heap(h, 5) && h[0] == 5);
  CHECK(datamunge_algorithms_is_max_heap(h, 0));

  CHECK_OK(datamunge_algorithms_heapsort_run(in, 3, none, &r));
  CHECK(r.size == 3 && r.data[0] == 1 && r.data[1] == 2 && r.data[2] == 3);
  /* build: sift(0,3): 3 vs 1, 3 vs 2 -> no swap */
  CHECK(r.build.sift_calls == 1 && r.build.key_comparisons == 2 && r.build.sift_swaps == 0);
  CHECK(r.extraction.root_swaps == 2);
  datamunge_algorithms_HeapSortRun_free(&r);

  CHECK_OK(datamunge_algorithms_heapsort_trace(in, 3, none, &t));
  CHECK(t.state_count == 4 && t.run.size == 3);
  CHECK(t.states[0].phase == DATAMUNGE_ALGORITHMS_HEAP_SORT_PHASE_INPUT && t.state_values[0] == 3);
  CHECK(t.states[3].phase == DATAMUNGE_ALGORITHMS_HEAP_SORT_PHASE_EXTRACT && t.states[3].heap_size == 1);
  CHECK(t.swap_count >= 2 && t.swaps[0].root_parking && t.swaps[0].left == 0 && t.swaps[0].right == 2);
  CHECK(t.captured_entries == 4 * 4 + t.swap_count);
  datamunge_algorithms_HeapSortTrace_free(&t);

  CHECK_OK(datamunge_algorithms_heapsort_trace(in, 0, none, &t));
  CHECK(t.state_count == 2 && t.swap_count == 0 && t.captured_entries == 2);
  datamunge_algorithms_HeapSortTrace_free(&t);

  CHECK_STATUS(datamunge_algorithms_heapsort_run(in, 3, small, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "heapsort complete input limit");
  CHECK_STATUS(datamunge_algorithms_heapsort_trace(in, 3, tcap, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "heapsort complete snapshot limit");
  tcap.max_trace_entries = 17;
  CHECK_STATUS(datamunge_algorithms_heapsort_trace(in, 3, tcap, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "heapsort online event limit");
  CHECK(t.swaps == NULL && t.states == NULL);
  return check_finish();
}
