/** @file realtime_scheduling_test.c
 *  @brief C tests for algorithms/realtime_scheduling.h. */
#include "../check.h"

#include <datamunge/algorithms/realtime_scheduling.h>
#include <datamunge/base/status.h>
#include <stdint.h>

int main(void) {
  /* U = 1/4 + 2/6 + 3/12 = 5/6. */
  const datamunge_algorithms_RTTask t[3] = {{1, 4, 1}, {2, 6, 2}, {3, 12, 3}};
  double u = 0;
  int ok = 0;
  CHECK_OK(datamunge_algorithms_rt_utilization(t, 3, &u));
  CHECK_NEAR(u, 5.0 / 6, 1e-15);
  CHECK_OK(datamunge_algorithms_edf_schedulable(t, 3, &ok));
  CHECK(ok == 1);
  CHECK_OK(datamunge_algorithms_rate_monotonic_schedulable(t, 3, &ok));
  CHECK(ok == 0); /* 0.833 > 3 (2^(1/3) - 1) = 0.7798 */
  CHECK_NEAR(datamunge_algorithms_rate_monotonic_bound(2), 0.8284271247461903, 1e-15);
  CHECK(datamunge_algorithms_rate_monotonic_bound(0) == 1);
  /* Exactly full utilization stays EDF-schedulable. */
  const datamunge_algorithms_RTTask full[2] = {{7, 2, 1}, {8, 4, 2}};
  CHECK_OK(datamunge_algorithms_edf_schedulable(full, 2, &ok));
  CHECK(ok == 1);
  const datamunge_algorithms_RTTask over[2] = {{7, 2, 1}, {8, 3, 2}};
  CHECK_OK(datamunge_algorithms_edf_schedulable(over, 2, &ok));
  CHECK(ok == 0);

  const datamunge_algorithms_RTTask order[3] = {{5, 10, 1}, {6, 3, 1}, {9, 10, 1}};
  size_t ids[3];
  CHECK_OK(datamunge_algorithms_rate_monotonic_priorities(order, 3, ids));
  CHECK(ids[0] == 6 && ids[1] == 5 && ids[2] == 9);

  size_t entries = 0;
  CHECK_OK(datamunge_algorithms_rt_trace_entries(t, 3, 12, &entries));
  CHECK(entries == 3 + 12 + (3 + 2 + 1));

  datamunge_algorithms_RTSimulation s;
  CHECK_OK(datamunge_algorithms_rt_simulate_work(t, 3, 12, DATAMUNGE_RT_EARLIEST_DEADLINE, &s));
  CHECK(!s.deadline_missed && s.work.busy_ticks == 10 && s.work.idle_ticks == 2 && s.work.jobs_completed == 6);
  CHECK(s.timeline[0].id == 1 && s.timeline[0].start == 0 && s.timeline[0].end == 1);
  datamunge_algorithms_RTSimulation_free(&s);

  datamunge_algorithms_RTTrace tr;
  CHECK_OK(datamunge_algorithms_rt_trace(over, 2, 6, DATAMUNGE_RT_RATE_MONOTONIC, 0, &tr));
  CHECK(tr.njobs == 5 && tr.nticks == 6 && tr.simulation.deadline_missed);
  CHECK(tr.jobs[1].task_index == 1 && tr.jobs[1].missed && tr.tick_jobs[0] == 0);
  {
    datamunge_plot_RPlot* rp = NULL;
    datamunge_plot_PlotView v;
    CHECK_OK(datamunge_plot_RPlot_create(&rp));
    datamunge_plot_PlotBuilder b = datamunge_plot_RPlot_builder(rp);
    CHECK_OK(datamunge_algorithms_plot_rt_schedule(&b, over, 2, tr.simulation.timeline, tr.simulation.ntimeline));
    datamunge_plot_RPlot_view(rp, &v);
    CHECK(v.n_series == tr.simulation.ntimeline && v.settings->x_max == 6);
    datamunge_plot_RPlot_free(rp);
  }
  datamunge_algorithms_RTTrace_free(&tr);
  CHECK_STATUS(datamunge_algorithms_rt_trace(t, 3, 12, 0, 5, &tr), DATAMUNGE_LENGTH_ERROR);
  CHECK_STR(datamunge_last_error(), "real-time capture limit exceeded");
  CHECK_STATUS(datamunge_algorithms_rt_simulate_work(t, 3, 12, 9, &s), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "invalid real-time scheduling policy");
  const datamunge_algorithms_RTTask bad[1] = {{SIZE_MAX, 1, 0}};
  CHECK_STATUS(datamunge_algorithms_rt_utilization(bad, 1, &u), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STATUS(datamunge_algorithms_rt_trace_entries(t, 3, -1, &entries), DATAMUNGE_INVALID_ARGUMENT);
  CHECK_STR(datamunge_last_error(), "negative real-time horizon");
  return check_finish();
}
