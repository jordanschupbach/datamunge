/** @file mark_sweep_test.c
 *  @brief The C mark-sweep model: demo heap partition, traces, quotas and validation. */
#include <datamunge/algorithms/mark_sweep.h>

#include "../check.h"

int main(void) {
  datamunge_algorithms_ObjectGraph g;
  datamunge_algorithms_mark_sweep_demo_graph(&g);
  CHECK(g.num_objects == 8 && g.row_count == 8 && g.root_count == 1 && g.size_count == 0);

  datamunge_algorithms_MarkSweepAnalysis a;
  CHECK_OK(datamunge_algorithms_mark_sweep_analyze(&g, &a));
  CHECK(a.live_count == 3 && a.live[0] == 0 && a.live[1] == 1 && a.live[2] == 2);
  CHECK(a.freed_count == 5 && a.freed[0] == 3 && a.freed[4] == 7);
  CHECK(a.work.scanned == 8 && a.work.live == 3 && a.work.reclaimed == 5 && a.work.marking.marks == 3);
  CHECK(a.marked_size == 8 && a.marked[2] && !a.marked[3]);
  datamunge_algorithms_MarkSweepAnalysis_free(&a);
  CHECK(a.live == NULL);

  datamunge_algorithms_MarkSweepTrace t;
  CHECK_OK(datamunge_algorithms_mark_sweep_trace(&g, 1000000, &t));
  CHECK(t.sweep_count == 8 && t.captured_entries == t.marking.captured_entries + 8);
  CHECK(t.sweep[3].object == 3 && !t.sweep[3].live && t.sweep[3].live_before == 3 && t.sweep[3].freed_after == 1);
  CHECK(t.analysis.live_count == 3);
  datamunge_algorithms_MarkSweepTrace_free(&t);
  CHECK(t.sweep == NULL);
  CHECK_STATUS(datamunge_algorithms_mark_sweep_trace(&g, 0, &t), DATAMUNGE_OK);
  const size_t needed = t.captured_entries;
  datamunge_algorithms_MarkSweepTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_mark_sweep_trace(&g, needed - 1, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Mark sweep: capture quota");
  CHECK(t.sweep == NULL);

  /* An empty heap. */
  datamunge_algorithms_ObjectGraph empty = {0, NULL, 0, NULL, 0, NULL, 0};
  CHECK_OK(datamunge_algorithms_mark_sweep_analyze(&empty, &a));
  CHECK(a.live_count == 0 && a.freed_count == 0 && a.work.scanned == 0);
  datamunge_algorithms_MarkSweepAnalysis_free(&a);

  /* An invalid root is rejected by the marking pass. */
  const int bad_root[] = {9};
  datamunge_algorithms_ObjectGraph bad = g;
  bad.roots = bad_root;
  CHECK(datamunge_algorithms_mark_sweep_analyze(&bad, &a) == DATAMUNGE_INVALID_ARGUMENT);
  CHECK(a.live == NULL);
  datamunge_algorithms_MarkSweepAnalysis_free(NULL);
  datamunge_algorithms_MarkSweepTrace_free(NULL);
  return check_finish();
}
