/* C tests for datamunge/algorithms/merge.h. */
#include "../check.h"

#include <datamunge/algorithms/merge.h>
#include <datamunge/base/alloc.h>

int main(void) {
  const int a[] = {1, 3, 5}, b[] = {2, 3, 6, 7};
  int* m = NULL;
  CHECK_OK(datamunge_algorithms_simple_merge(a, 3, b, 4, &m));
  const int expected[] = {1, 2, 3, 3, 5, 6, 7};
  int same = 1;
  for (int i = 0; i < 7; ++i) same &= m[i] == expected[i];
  CHECK(same);
  datamunge_free(m);
  const int unsorted[] = {2, 1};
  CHECK_STATUS(datamunge_algorithms_simple_merge(unsorted, 2, b, 4, &m), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "merge unsorted run");

  const int c[] = {3, 4};
  const datamunge_algorithms_MergeRun runs[] = {{a, 3}, {NULL, 0}, {b, 4}, {c, 2}};
  datamunge_algorithms_MergeAnalysis r;
  CHECK_OK(datamunge_algorithms_k_way_merge_analyze(runs, 4, false, &r));
  CHECK(r.value_count == 9 && r.values[0] == 1 && r.values[8] == 7);
  same = 1;
  for (size_t i = 1; i < r.value_count; ++i) same &= r.values[i - 1] <= r.values[i];
  CHECK(same);
  CHECK(r.work.input_values == 9 && r.work.pushes == 9 && r.work.pops == 9 && r.work.peak_heap == 3);
  CHECK(r.work.node_comparisons > 0 && r.work.discarded_duplicates == 0);
  datamunge_algorithms_MergeAnalysis_free(&r);
  CHECK_OK(datamunge_algorithms_k_way_merge_analyze(runs, 4, true, &r));
  CHECK(r.value_count == 7 && r.work.discarded_duplicates == 2 && r.work.emitted == 7);
  datamunge_algorithms_MergeAnalysis_free(&r);
  CHECK_OK(datamunge_algorithms_k_way_merge_analyze(NULL, 0, false, &r));
  CHECK(r.value_count == 0 && r.work.peak_heap == 0);
  datamunge_algorithms_MergeAnalysis_free(&r);

  datamunge_algorithms_MergeTrace t;
  CHECK_OK(datamunge_algorithms_k_way_merge_trace(runs, 4, false, 0, &t));
  CHECK(t.list_count == 4 && t.lists[2].size == 4 && t.lists[2].data[3] == 7);
  CHECK(t.step_count == 18 && t.captured_entries == 4 + 9 + 18);
  CHECK(t.steps[0].kind == DATAMUNGE_ALGORITHMS_MERGE_PUSH && t.steps[0].heap_before == 0 && t.steps[0].heap_after == 1);
  datamunge_algorithms_MergeTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_k_way_merge_trace(runs, 4, false, 30, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "merge trace quota");
  CHECK(t.steps == NULL && t.lists == NULL);
  return check_finish();
}
