/* C tests for datamunge/algorithms/shortest_first.h. */
#include <datamunge/algorithms/shortest_first.h>

#include <limits.h>

#include "../check.h"

int main(void) {
  /* P1 arrives at 0 (burst 8), P2 at 1 (burst 4), P3 at 2 (burst 2). */
  const datamunge_algorithms_SchedProcess p[3] = {{1, 0, 8}, {2, 1, 4}, {3, 2, 2}};
  const datamunge_algorithms_ShortestFirstOptions o = {100000, 20000000, 1000000};
  datamunge_algorithms_ShortestFirstRun r;
  CHECK_OK(datamunge_algorithms_shortest_job_next_run(p, 3, o, &r));
  /* SJN: P1 0-8, P3 8-10, P2 10-14. */
  CHECK(r.schedule.gantt_count == 3 && r.schedule.gantt[1].id == 3 && r.schedule.gantt[2].end == 14);
  CHECK(r.schedule.metric_count == 3 && r.schedule.metrics[1].completion == 14 && r.schedule.metrics[1].waiting == 9);
  CHECK(r.schedule.avg_waiting == (0.0 + 9 + 6) / 3 && r.preemptions == 0 && r.dispatches == 3 && r.decisions == NULL);
  datamunge_algorithms_ShortestFirstRun_free(&r);

  CHECK_OK(datamunge_algorithms_shortest_remaining_time_trace(p, 3, o, &r));
  /* SRT: P1 0-1, P2 1-2, P3 2-4, P2 4-7, P1 7-14. */
  CHECK(r.schedule.gantt_count == 5 && r.schedule.gantt[2].id == 3 && r.schedule.gantt[4].start == 7);
  CHECK(r.preemptions == 2 && r.decision_count == 5 && r.process_count == 3);
  CHECK(r.remaining_values[3 * 1 + 0] == 7 && r.decisions[1].time == 1 && r.decisions[1].end == 2);
  datamunge_algorithms_ShortestFirstRun_free(&r);

  /* Idle gap: one process arriving at 5. */
  const datamunge_algorithms_SchedProcess late[1] = {{9, 5, 1}};
  CHECK_OK(datamunge_algorithms_shortest_job_next_trace(late, 1, o, &r));
  CHECK(r.decision_count == 2 && r.decisions[0].idle && r.decisions[0].end == 5 && r.schedule.metrics[0].completion == 6);
  datamunge_algorithms_ShortestFirstRun_free(&r);

  const datamunge_algorithms_SchedProcess dup[2] = {{1, 0, 1}, {1, 0, 1}};
  CHECK_STATUS(datamunge_algorithms_shortest_job_next_run(dup, 2, o, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "shortest: process rows");
  const datamunge_algorithms_SchedProcess big[2] = {{1, 0, INT_MAX}, {2, 0, 1}};
  CHECK_STATUS(datamunge_algorithms_shortest_job_next_run(big, 2, o, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "shortest: time capacity");
  datamunge_algorithms_ShortestFirstOptions tight = o;
  tight.max_comparisons = 4;
  CHECK_STATUS(datamunge_algorithms_shortest_job_next_run(p, 3, tight, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "shortest: scans");
  tight = o;
  tight.max_records = 5;
  CHECK_STATUS(datamunge_algorithms_shortest_job_next_trace(p, 3, tight, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "shortest: history");
  tight.max_processes = 2;
  CHECK_STATUS(datamunge_algorithms_shortest_job_next_run(p, 3, tight, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "shortest: processes");
  CHECK_OK(datamunge_algorithms_shortest_job_next_run(NULL, 0, o, &r));
  CHECK(r.schedule.metric_count == 0 && r.schedule.avg_waiting == 0);
  datamunge_algorithms_ShortestFirstRun_free(&r);
  return check_finish();
}
