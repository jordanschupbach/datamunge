/** @file mark_compact_test.c
 *  @brief The C mark-compact model: demo forwarding, rewrites, traces, quotas and validation. */
#include <datamunge/algorithms/mark_compact.h>

#include "../check.h"

int main(void) {
  datamunge_algorithms_ObjectGraph g;
  datamunge_algorithms_mark_compact_demo_graph(&g);
  CHECK(g.num_objects == 10 && g.root_count == 1);

  datamunge_algorithms_MarkCompactAnalysis a;
  CHECK_OK(datamunge_algorithms_mark_compact_analyze(&g, &a));
  CHECK(a.order_count == 5 && a.new_address[2] == 1 && a.new_address[3] == -1 && a.new_address[8] == 4);
  for (size_t k = 0; k < 5; ++k) CHECK(a.order[k] == (int)(2 * k));
  /* Survivor k (old id 2k) references new slot k + 1, except the chain end. */
  for (size_t k = 0; k < 4; ++k) CHECK(a.ref_offsets[k + 1] - a.ref_offsets[k] == 1 && a.refs[a.ref_offsets[k]] == (int)k + 1);
  CHECK(a.ref_offsets[5] == a.ref_offsets[4]);
  CHECK(a.root_count == 1 && a.relocated_roots[0] == 0);
  CHECK(a.work.scanned == 10 && a.work.forwarded == 5 && a.work.references == 4 && a.work.rewritten == 4 && a.work.roots == 1);
  datamunge_algorithms_MarkCompactAnalysis_free(&a);
  CHECK(a.order == NULL);

  datamunge_algorithms_MarkCompactTrace t;
  CHECK_OK(datamunge_algorithms_mark_compact_trace(&g, 1000000, &t));
  CHECK(t.forwarding_count == 10 && t.reference_count == 4 && t.root_count == 1);
  CHECK(t.forwarding[0].assigned == 0 && t.forwarding[1].assigned == -1 && t.forwarding[2].next_after == 2);
  CHECK(t.references[0].target_new == 1 && t.roots[0].new_slot == 0);
  CHECK(t.captured_entries == t.marking.captured_entries + 15);
  const size_t needed = t.captured_entries;
  datamunge_algorithms_MarkCompactTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_mark_compact_trace(&g, needed - 1, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Mark compact: capture quota");
  CHECK(t.forwarding == NULL);
  CHECK_OK(datamunge_algorithms_mark_compact_trace(&g, needed, &t));
  datamunge_algorithms_MarkCompactTrace_free(&t);

  /* Duplicate roots and self references. */
  const int r0[] = {0, 0, 1}, r1[] = {1};
  const datamunge_algorithms_ObjectGraphRow rows[3] = {{r0, 3}, {r1, 1}, {NULL, 0}};
  const int roots[] = {1, 1};
  datamunge_algorithms_ObjectGraph h = {3, rows, 3, roots, 2, NULL, 0};
  CHECK_OK(datamunge_algorithms_mark_compact_analyze(&h, &a));
  CHECK(a.order_count == 1 && a.order[0] == 1 && a.refs[0] == 0 && a.root_count == 2 && a.relocated_roots[1] == 0);
  datamunge_algorithms_MarkCompactAnalysis_free(&a);

  h.num_objects = 4; /* row count mismatch */
  CHECK(datamunge_algorithms_mark_compact_analyze(&h, &a) == DATAMUNGE_INVALID_ARGUMENT);
  datamunge_algorithms_MarkCompactAnalysis_free(NULL);
  datamunge_algorithms_MarkCompactTrace_free(NULL);
  return check_finish();
}
