/** @file push_relabel_test.c
 *  @brief The C FIFO push-relabel API: CLRS network, cuts, histories, limits and errors. */
#include <datamunge/algorithms/push_relabel.h>
#include <math.h>
#include <stdint.h>

#include "../check.h"

int main(void) {
  /* CLRS Figure 26.1: maximum flow 23. */
  const datamunge_algorithms_FlowEdge e[] = {{0, 1, 16}, {0, 2, 13}, {1, 3, 12}, {2, 1, 4}, {2, 4, 14},
                                             {3, 2, 9},  {3, 5, 20}, {4, 3, 7},  {4, 5, 4}};
  datamunge_algorithms_PushRelabelTrace t;
  CHECK_OK(datamunge_algorithms_push_relabel_run(6, e, 9, 0, 5, NULL, true, &t));
  CHECK(t.result.max_flow == 23 && t.result.edge_count == 9 && t.vertex_count == 6);
  double out_of_source = t.result.edge_flow[0] + t.result.edge_flow[1];
  CHECK(out_of_source == 23);
  for (size_t i = 0; i < 9; ++i) CHECK(t.result.edge_flow[i] >= 0 && t.result.edge_flow[i] <= e[i].capacity);
  /* Conservation at interior vertices. */
  for (size_t v = 1; v < 5; ++v) {
    double net = 0;
    for (size_t i = 0; i < 9; ++i) net += (e[i].to == v ? 1 : 0) * t.result.edge_flow[i] - (e[i].from == v ? 1 : 0) * t.result.edge_flow[i];
    CHECK(net == 0 && t.excess[v] == 0);
  }
  CHECK(t.result.min_cut_size >= 1 && t.result.min_cut_source_side[0] == 0);
  CHECK(t.work.operations == t.work.arc_inspections + t.work.pushes + t.work.relabels + t.work.queue_pops);
  CHECK(t.initial_heights[0] == 6 && t.initial_excess[3] == 0);
  CHECK(t.events[0].kind == DATAMUNGE_ALGORITHMS_PREFLOW_PUSH && t.events[0].preflow && t.events[0].amount == 16);
  CHECK(t.captured_entries == 1 + 9 + 12 + t.event_count);
  size_t relabels = 0;
  for (size_t i = 0; i < t.event_count; ++i)
    if (t.events[i].kind == DATAMUNGE_ALGORITHMS_PREFLOW_RELABEL) {
      ++relabels;
      CHECK(t.events[i].input == SIZE_MAX && t.events[i].height_after > t.events[i].height_before);
    }
  CHECK(relabels == t.work.relabels);
  datamunge_algorithms_PushRelabelTrace_free(&t);
  CHECK(t.events == NULL && t.heights == NULL);

  /* Self loop, parallel edges and no capture. */
  const datamunge_algorithms_FlowEdge f[] = {{0, 0, 5}, {0, 1, 1}, {0, 1, 2.5}, {1, 1, 3}};
  CHECK_OK(datamunge_algorithms_push_relabel_run(2, f, 4, 0, 1, NULL, false, &t));
  CHECK(t.result.max_flow == 3.5 && t.result.edge_flow[0] == 0 && t.result.edge_flow[2] == 2.5 && t.events == NULL);
  datamunge_algorithms_PushRelabelTrace_free(&t);

  CHECK_STATUS(datamunge_algorithms_push_relabel_run(2, f, 4, 0, 0, NULL, false, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "preflow terminals");
  const datamunge_algorithms_FlowEdge bad[] = {{0, 1, -1}};
  CHECK_STATUS(datamunge_algorithms_push_relabel_run(2, bad, 1, 0, 1, NULL, false, &t), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "preflow invalid edge");
  const datamunge_algorithms_FlowEdge inf[] = {{0, 1, INFINITY}};
  CHECK_STATUS(datamunge_algorithms_push_relabel_run(2, inf, 1, 0, 1, NULL, false, &t), DATAMUNGE_INVALID_ARGUMENT);
  datamunge_algorithms_PushRelabelOptions o = datamunge_algorithms_PushRelabelOptions_default();
  CHECK(o.max_operations == 10000000 && o.max_trace_entries == 1000000);
  o.max_operations = 5;
  CHECK_STATUS(datamunge_algorithms_push_relabel_run(6, e, 9, 0, 5, &o, false, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "preflow work cap");
  o = datamunge_algorithms_PushRelabelOptions_default();
  o.max_trace_entries = 25;
  CHECK_STATUS(datamunge_algorithms_push_relabel_run(6, e, 9, 0, 5, &o, true, &t), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "preflow history cap");
  CHECK(t.result.edge_flow == NULL);
  /* Overflowing excess. */
  const datamunge_algorithms_FlowEdge big[] = {{0, 1, 1.7e308}, {0, 1, 1.7e308}};
  CHECK_STATUS(datamunge_algorithms_push_relabel_run(2, big, 2, 0, 1, NULL, false, &t), DATAMUNGE_OVERFLOW);
  CHECK_STR(datamunge_last_error(), "preflow nonfinite update");
  datamunge_algorithms_PushRelabelTrace_free(NULL);
  return check_finish();
}
