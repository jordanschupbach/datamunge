/** @file round_robin_test.c
 *  @brief C tests for algorithms/round_robin.h. */
#include "../check.h"

#include <datamunge/algorithms/round_robin.h>
#include <datamunge/base/status.h>

int main(void) {
  /* Classic example: bursts 5, 3, 1 arriving at 0, 1, 2 with quantum 2. */
  const datamunge_algorithms_SchedProcess p[3] = {{10, 0, 5}, {20, 1, 3}, {30, 2, 1}};
  const datamunge_algorithms_RoundRobinOptions o = {1000000, 1000000, 10000000, 1000000};
  datamunge_algorithms_RoundRobinRun r;
  CHECK_OK(datamunge_algorithms_round_robin_run(p, 3, 2, &o, 1, &r));
  CHECK(r.busy_ticks == 9 && r.result.metric_count == 3);
  /* Order: 10[0,2) 20[2,4) 30[4,5) 10[5,7) 20[7,8) 10[8,9). */
  CHECK(r.result.gantt_count == 6 && r.result.gantt[3].id == 10 && r.result.gantt[3].start == 5);
  CHECK(r.result.metrics[0].completion == 9 && r.result.metrics[1].completion == 8 && r.result.metrics[2].completion == 5);
  CHECK_NEAR(r.result.avg_waiting, (4.0 + 4.0 + 2.0) / 3, 1e-15);
  CHECK(r.dispatches == 6 && r.preemptions == 3 && r.nsteps == 6);
  CHECK(r.steps[1].before_count == 3 &&  r.queue_ids[r.steps[1].before_first] == 1);
  {
    datamunge_plot_RPlot* rp = NULL;
    datamunge_plot_PlotView v;
    CHECK_OK(datamunge_plot_RPlot_create(&rp));
    datamunge_plot_PlotBuilder b = datamunge_plot_RPlot_builder(rp);
    CHECK_OK(datamunge_algorithms_plot_round_robin_schedule(&b, p, 3, r.result.gantt, r.result.gantt_count, 1000000));
    datamunge_plot_RPlot_view(rp, &v);
    CHECK(v.n_series == 6 && v.settings->x_max == 9);
    CHECK_STATUS(datamunge_algorithms_plot_round_robin_schedule(&b, p, 3, r.result.gantt, r.result.gantt_count, 2),
                 DATAMUNGE_LENGTH_ERROR);
    datamunge_plot_RPlot_free(rp);
  }
  datamunge_algorithms_RoundRobinRun_free(&r);
  CHECK(r.steps == NULL);

  CHECK_STATUS(datamunge_algorithms_round_robin_run(p, 3, 0, &o, 0, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "round robin: quantum");
  const datamunge_algorithms_SchedProcess dup[2] = {{1, 0, 1}, {1, 0, 1}};
  CHECK_STATUS(datamunge_algorithms_round_robin_run(dup, 2, 1, &o, 0, &r), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "round robin: process");
  const datamunge_algorithms_RoundRobinOptions tight = {0, 0, 5, 0};
  CHECK_STATUS(datamunge_algorithms_round_robin_run(p, 3, 2, &tight, 0, &r), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "round robin: arrival work policy");
  CHECK_OK(datamunge_algorithms_round_robin_run(NULL, 0, 1, &o, 0, &r));
  CHECK(r.result.metric_count == 0 && r.result.avg_waiting == 0);
  datamunge_algorithms_RoundRobinRun_free(&r);
  return check_finish();
}
