/** @file reference_counting_test.c
 *  @brief C tests for reference_counting.h. */
#include <datamunge/algorithms/reference_counting.h>

#include "../check.h"

int main(void) {
  /* 0 -> 1, 2 <-> 3 cycle, 3 -> 4; root {1} */
  const int r0[] = {1}, r2[] = {3}, r3[] = {2, 4};
  const datamunge_algorithms_ObjectGraphRow rows[5] = {{r0, 1}, {NULL, 0}, {r2, 1}, {r3, 2}, {NULL, 0}};
  const int roots[] = {1};
  const datamunge_algorithms_ObjectGraph g = {5, rows, 5, roots, 1, NULL, 0};
  datamunge_algorithms_RefCountOptions o = datamunge_algorithms_reference_counting_default_options();
  datamunge_algorithms_RefCountRun r;
  datamunge_algorithms_RefCountChain c;
  CHECK(o.max_objects == 1000000 && o.max_operations == 10000000 && o.max_trace_entries == 1000000);
  CHECK_OK(datamunge_algorithms_reference_counting_run(&g, NULL, true, &r));
  CHECK(r.result.object_count == 5);
  CHECK(r.result.refcount[0] == 0 && r.result.refcount[1] == 2 && r.result.refcount[2] == 1);
  CHECK(r.freed_count == 1 && r.freed_order[0] == 0 && r.result.freed[0] && !r.result.freed[1]);
  CHECK(r.final_counts[1] == 1 && r.decrements == 1 && r.increments == 5);
  CHECK(r.result.leaked_count == 3 && r.result.leaked[0] == 2 && r.result.leaked[2] == 4);
  CHECK(r.event_count == 7 && r.events[0].kind == DATAMUNGE_ALGORITHMS_REFCOUNT_ROOT && r.events[0].source == -1);
  CHECK(r.events[5].kind == DATAMUNGE_ALGORITHMS_REFCOUNT_FREE && r.events[6].kind == DATAMUNGE_ALGORITHMS_REFCOUNT_RELEASE);
  datamunge_algorithms_RefCountRun_free(&r);
  CHECK_OK(datamunge_algorithms_reference_counting_run(&g, &o, false, &r));
  CHECK(r.event_count == 0 && r.events == NULL && r.operations == 5 + 5 + 2 + 5);
  datamunge_algorithms_RefCountRun_free(&r);

  o.max_operations = 3;
  CHECK_STATUS(datamunge_algorithms_reference_counting_run(&g, &o, false, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "reference counting: work policy");
  o.max_operations = 0;
  o.max_trace_entries = 2;
  CHECK_STATUS(datamunge_algorithms_reference_counting_run(&g, &o, true, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "reference counting: history policy");
  o.max_objects = 4;
  CHECK_STATUS(datamunge_algorithms_reference_counting_run(&g, &o, false, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "reference counting: input policy");

  CHECK_OK(datamunge_algorithms_reference_count_chain(4, true, 0, &c));
  CHECK(c.graph.num_objects == 4 && c.graph.row_count == 4 && c.graph.root_count == 1 && c.graph.roots[0] == 0);
  CHECK(c.graph.refs[2].count == 1 && c.graph.refs[2].ids[0] == 3 && c.graph.refs[3].count == 0);
  CHECK_OK(datamunge_algorithms_reference_counting_run(&c.graph, NULL, false, &r));
  CHECK(r.freed_count == 0 && r.result.leaked_count == 0);
  datamunge_algorithms_RefCountRun_free(&r);
  datamunge_algorithms_RefCountChain_free(&c);
  CHECK_OK(datamunge_algorithms_reference_count_chain(3, false, 0, &c));
  CHECK_OK(datamunge_algorithms_reference_counting_run(&c.graph, NULL, false, &r));
  CHECK(r.freed_count == 3 && r.freed_order[2] == 2);
  datamunge_algorithms_RefCountRun_free(&r);
  datamunge_algorithms_RefCountChain_free(&c);
  CHECK_STATUS(datamunge_algorithms_reference_count_chain(9, false, 8, &c), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "reference_count_chain: input policy");
  return check_finish();
}
