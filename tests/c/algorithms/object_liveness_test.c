/** @file object_liveness_test.c
 *  @brief C tests for object_liveness.h. */
#include <datamunge/algorithms/object_liveness.h>
#include <datamunge/base/alloc.h>
#include <stdint.h>

#include "../check.h"

int main(void) {
  /* 0 -> 1 -> 0 (cycle), 2 -> 3 unreachable; roots {0, 0} */
  const int r0[] = {1}, r1[] = {0, 1}, r2[] = {3}, bad_ids[] = {4};
  const datamunge_algorithms_ObjectGraphRow rows[4] = {{r0, 1}, {r1, 2}, {r2, 1}, {NULL, 0}};
  const int roots[] = {0, 0};
  datamunge_algorithms_ObjectGraph g = {4, rows, 4, roots, 2, NULL, 0};
  datamunge_algorithms_ObjectLivenessAnalysis a;
  datamunge_algorithms_ObjectLivenessTrace t;
  char* m = NULL;
  CHECK_OK(datamunge_algorithms_object_liveness_analyze(&g, &a));
  CHECK(a.marked_size == 4 && a.marked[0] == 1 && a.marked[1] == 1 && a.marked[2] == 0 && a.marked[3] == 0);
  CHECK(a.work.roots == 2 && a.work.marks == 2 && a.work.pops == 2 && a.work.references == 3);
  CHECK(a.work.maximum_stack == 1 && a.work.initialized == 4 && a.work.validation.references == 4);
  datamunge_algorithms_ObjectLivenessAnalysis_free(&a);

  CHECK_OK(datamunge_algorithms_object_liveness_trace(&g, 0, &t));
  /* root, root, pop 0, ref 1, pop 1, ref 0, ref 1 */
  CHECK(t.event_count == 7);
  CHECK(t.events[0].kind == DATAMUNGE_ALGORITHMS_OBJECT_MARK_ROOT && t.events[0].pushed);
  CHECK(t.events[1].already_marked && !t.events[1].pushed);
  CHECK(t.events[2].kind == DATAMUNGE_ALGORITHMS_OBJECT_MARK_POP && t.events[2].slot == SIZE_MAX);
  CHECK(t.events[3].kind == DATAMUNGE_ALGORITHMS_OBJECT_MARK_REFERENCE && t.events[3].parent == 0);
  CHECK(t.captured_entries == 2 * 4 + 4 + 2 + 7);
  datamunge_algorithms_ObjectLivenessTrace_free(&t);
  CHECK_STATUS(datamunge_algorithms_object_liveness_trace(&g, 20, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "Object liveness: capture quota");

  CHECK_OK(datamunge_algorithms_reachable_from_roots(&g, &m));
  CHECK(m[0] && m[1] && !m[2] && !m[3]);
  datamunge_free(m);

  {
    const datamunge_algorithms_ObjectGraphRow bad_rows[4] = {{bad_ids, 1}, {NULL, 0}, {NULL, 0}, {NULL, 0}};
    g.refs = bad_rows;
    CHECK_STATUS(datamunge_algorithms_object_liveness_analyze(&g, &a), DATAMUNGE_INVALID_ARGUMENT);
  }
  g.num_objects = 0;
  g.row_count = 0;
  g.root_count = 0;
  CHECK_OK(datamunge_algorithms_reachable_from_roots(&g, &m));
  CHECK(m == NULL);
  return check_finish();
}
