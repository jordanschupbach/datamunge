/** @file cpu_schedule_types_test.c
 *  @brief The C scheduling records: initialization and result release. */
#include <datamunge/algorithms/cpu_schedule_types.h>
#include <datamunge/base/alloc.h>

#include "../check.h"

int main(void) {
  datamunge_algorithms_SchedProcess p = {7, 2, 5};
  CHECK(p.id == 7 && p.arrival == 2 && p.burst == 5);
  datamunge_algorithms_SchedMetrics m = {7, 8, 6, 1};
  CHECK(m.turnaround - m.waiting == p.burst);
  datamunge_algorithms_GanttSegment g = {7, 2, 5};
  CHECK(g.end - g.start == 3);
  datamunge_algorithms_ScheduleResult r = {0};
  r.metrics = datamunge_alloc(2 * sizeof *r.metrics);
  r.metric_count = 2;
  r.gantt = datamunge_alloc(sizeof *r.gantt);
  r.gantt_count = 1;
  r.avg_waiting = 1.5;
  CHECK(r.metrics != NULL && r.gantt != NULL);
  datamunge_algorithms_ScheduleResult_free(&r);
  CHECK(r.metrics == NULL && r.gantt == NULL && r.metric_count == 0 && r.avg_waiting == 0.0);
  datamunge_algorithms_ScheduleResult_free(NULL);
  return check_finish();
}
