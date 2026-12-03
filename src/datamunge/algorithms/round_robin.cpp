/// @file round_robin.cpp
/// @brief C++ API over the C round-robin scheduler (datamunge/algorithms/round_robin.h).
#include <datamunge/algorithms/round_robin.h>
#include <datamunge/algorithms/round_robin.hpp>

#include "../plot/detail/builder.hpp"
#include <datamunge/base/bridge.hpp>

#include <cstddef>
#include <type_traits>

namespace datamunge::algorithms {
static_assert(sizeof(SchedProcess) == sizeof(datamunge_algorithms_SchedProcess) &&
              std::is_standard_layout_v<SchedProcess> &&
              offsetof(SchedProcess, arrival) == offsetof(datamunge_algorithms_SchedProcess, arrival) &&
              offsetof(SchedProcess, burst) == offsetof(datamunge_algorithms_SchedProcess, burst));
static_assert(sizeof(GanttSegment) == sizeof(datamunge_algorithms_GanttSegment) &&
              std::is_standard_layout_v<GanttSegment> &&
              offsetof(GanttSegment, start) == offsetof(datamunge_algorithms_GanttSegment, start) &&
              offsetof(GanttSegment, end) == offsetof(datamunge_algorithms_GanttSegment, end));
static_assert(sizeof(SchedMetrics) == sizeof(datamunge_algorithms_SchedMetrics) &&
              std::is_standard_layout_v<SchedMetrics>);

namespace {
/// @brief Runs the C scheduler and converts the result.
RoundRobinRun solve(const std::vector<SchedProcess>& processes, int quantum, const RoundRobinOptions& o,
                    bool capture) {
  const datamunge_algorithms_RoundRobinOptions options{o.max_processes, o.max_busy_ticks, o.max_arrival_checks,
                                                       o.max_trace_entries};
  datamunge_algorithms_RoundRobinRun r{};
  base::check(datamunge_algorithms_round_robin_run(
      reinterpret_cast<const datamunge_algorithms_SchedProcess*>(processes.data()), processes.size(), quantum,
      &options, capture ? 1 : 0, &r));
  struct Owner {
    datamunge_algorithms_RoundRobinRun* p;
    ~Owner() { datamunge_algorithms_RoundRobinRun_free(p); }
  } owner{&r};
  RoundRobinRun out;
  const auto* metrics = reinterpret_cast<const SchedMetrics*>(r.result.metrics);
  out.result.metrics.assign(metrics, metrics + r.result.metric_count);
  const auto* gantt = reinterpret_cast<const GanttSegment*>(r.result.gantt);
  out.result.gantt.assign(gantt, gantt + r.result.gantt_count);
  out.result.avg_waiting    = r.result.avg_waiting;
  out.result.avg_turnaround = r.result.avg_turnaround;
  out.busy_ticks            = r.busy_ticks;
  out.arrival_checks        = r.arrival_checks;
  out.dispatches            = r.dispatches;
  out.preemptions           = r.preemptions;
  out.idle_jumps            = r.idle_jumps;
  out.steps.reserve(r.nsteps);
  for (std::size_t k = 0; k < r.nsteps; ++k) {
    const auto&    s = r.steps[k];
    RoundRobinStep step;
    step.process_index    = s.process_index;
    step.start            = s.start;
    step.end              = s.end;
    step.remaining_before = s.remaining_before;
    step.remaining_after  = s.remaining_after;
    step.ready_before.assign(r.queue_ids + s.before_first, r.queue_ids + s.before_first + s.before_count);
    step.ready_after.assign(r.queue_ids + s.after_first, r.queue_ids + s.after_first + s.after_count);
    out.steps.push_back(std::move(step));
  }
  return out;
}
} // namespace

RoundRobinRun round_robin_run(const std::vector<SchedProcess>& p, int q, const RoundRobinOptions& o) {
  return solve(p, q, o, false);
}
RoundRobinRun round_robin_trace(const std::vector<SchedProcess>& p, int q, const RoundRobinOptions& o) {
  return solve(p, q, o, true);
}
ScheduleResult round_robin(const std::vector<SchedProcess>& p, int q) { return solve(p, q, {}, false).result; }

graphics::RPlot plot_round_robin_schedule(const std::vector<SchedProcess>& processes, const ScheduleResult& schedule,
                                          std::size_t max_segments) {
  auto plot = graphics::RPlot::create();
  {
    graphics::detail::Builder b(plot);
    base::check(datamunge_algorithms_plot_round_robin_schedule(
        b.c(), reinterpret_cast<const datamunge_algorithms_SchedProcess*>(processes.data()), processes.size(),
        reinterpret_cast<const datamunge_algorithms_GanttSegment*>(schedule.gantt.data()), schedule.gantt.size(),
        max_segments));
  }
  return plot;
}
} // namespace datamunge::algorithms
