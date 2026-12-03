/// @file realtime_scheduling.cpp
/// @brief C++ API over the C periodic schedulers (datamunge/algorithms/realtime_scheduling.h).
#include <datamunge/algorithms/realtime_scheduling.h>
#include <datamunge/algorithms/realtime_scheduling.hpp>

#include "../plot/detail/builder.hpp"
#include <datamunge/base/bridge.hpp>

#include <cstddef>
#include <type_traits>

namespace datamunge::algorithms {
static_assert(sizeof(RTTask) == sizeof(datamunge_algorithms_RTTask) && std::is_standard_layout_v<RTTask> &&
              offsetof(RTTask, period) == offsetof(datamunge_algorithms_RTTask, period) &&
              offsetof(RTTask, wcet) == offsetof(datamunge_algorithms_RTTask, wcet));
static_assert(sizeof(RTSlice) == sizeof(datamunge_algorithms_RTSlice) && std::is_standard_layout_v<RTSlice> &&
              offsetof(RTSlice, start) == offsetof(datamunge_algorithms_RTSlice, start) &&
              offsetof(RTSlice, end) == offsetof(datamunge_algorithms_RTSlice, end));
static_assert(sizeof(RTJob) == sizeof(datamunge_algorithms_RTJob) && std::is_standard_layout_v<RTJob> &&
              offsetof(RTJob, release) == offsetof(datamunge_algorithms_RTJob, release) &&
              offsetof(RTJob, deadline) == offsetof(datamunge_algorithms_RTJob, deadline) &&
              offsetof(RTJob, executed) == offsetof(datamunge_algorithms_RTJob, executed) &&
              offsetof(RTJob, completion) == offsetof(datamunge_algorithms_RTJob, completion) &&
              offsetof(RTJob, missed) == offsetof(datamunge_algorithms_RTJob, missed));
static_assert(static_cast<int>(RTPolicy::earliest_deadline) == DATAMUNGE_RT_EARLIEST_DEADLINE &&
              static_cast<int>(RTPolicy::rate_monotonic) == DATAMUNGE_RT_RATE_MONOTONIC);

namespace {
/// @brief C view of the tasks.
const datamunge_algorithms_RTTask* c(const std::vector<RTTask>& tasks) noexcept {
  return reinterpret_cast<const datamunge_algorithms_RTTask*>(tasks.data());
}
/// @brief C policy value (any value passes through for validation).
int c(RTPolicy policy) noexcept { return static_cast<int>(policy); }
/// @brief C++ counters of C counters.
RTWork to_cpp(const datamunge_algorithms_RTWork& w) {
  RTWork out;
  out.ticks           = w.ticks;
  out.release_checks  = w.release_checks;
  out.jobs_released   = w.jobs_released;
  out.jobs_completed  = w.jobs_completed;
  out.busy_ticks      = w.busy_ticks;
  out.idle_ticks      = w.idle_ticks;
  out.deadline_misses = w.deadline_misses;
  out.peak_ready      = w.peak_ready;
  out.preemptions     = w.preemptions;
  return out;
}
/// @brief C++ simulation of a C simulation.
RTSimulation to_cpp(const datamunge_algorithms_RTSimulation& s) {
  RTSimulation out;
  const auto*  first = reinterpret_cast<const RTSlice*>(s.timeline);
  out.schedule.timeline.assign(first, first + s.ntimeline);
  out.schedule.deadline_missed = s.deadline_missed != 0;
  out.work                     = to_cpp(s.work);
  return out;
}
} // namespace

double rt_utilization(const std::vector<RTTask>& tasks) {
  double out = 0;
  base::check(datamunge_algorithms_rt_utilization(c(tasks), tasks.size(), &out));
  return out;
}
bool edf_schedulable(const std::vector<RTTask>& tasks) {
  int out = 0;
  base::check(datamunge_algorithms_edf_schedulable(c(tasks), tasks.size(), &out));
  return out != 0;
}
double rate_monotonic_bound(std::size_t n) { return datamunge_algorithms_rate_monotonic_bound(n); }
bool rate_monotonic_schedulable(const std::vector<RTTask>& tasks) {
  int out = 0;
  base::check(datamunge_algorithms_rate_monotonic_schedulable(c(tasks), tasks.size(), &out));
  return out != 0;
}
std::vector<std::size_t> rate_monotonic_priorities(const std::vector<RTTask>& tasks) {
  std::vector<std::size_t> out(tasks.size());
  base::check(datamunge_algorithms_rate_monotonic_priorities(c(tasks), tasks.size(), out.data()));
  return out;
}
std::size_t rt_trace_entries(const std::vector<RTTask>& tasks, int horizon) {
  std::size_t out = 0;
  base::check(datamunge_algorithms_rt_trace_entries(c(tasks), tasks.size(), horizon, &out));
  return out;
}
RTSimulation rt_simulate_work(const std::vector<RTTask>& tasks, int horizon, RTPolicy policy) {
  datamunge_algorithms_RTSimulation s{};
  base::check(datamunge_algorithms_rt_simulate_work(c(tasks), tasks.size(), horizon, c(policy), &s));
  struct Owner {
    datamunge_algorithms_RTSimulation* p;
    ~Owner() { datamunge_algorithms_RTSimulation_free(p); }
  } owner{&s};
  return to_cpp(s);
}
RTTrace rt_trace(const std::vector<RTTask>& tasks, int horizon, RTPolicy policy, std::size_t max_entries) {
  datamunge_algorithms_RTTrace t{};
  base::check(datamunge_algorithms_rt_trace(c(tasks), tasks.size(), horizon, c(policy), max_entries, &t));
  struct Owner {
    datamunge_algorithms_RTTrace* p;
    ~Owner() { datamunge_algorithms_RTTrace_free(p); }
  } owner{&t};
  RTTrace trace;
  trace.tasks            = tasks;
  trace.horizon          = horizon;
  trace.policy           = policy;
  trace.captured_entries = t.captured_entries;
  const auto* jobs       = reinterpret_cast<const RTJob*>(t.jobs);
  trace.jobs.assign(jobs, jobs + t.njobs);
  trace.tick_jobs.assign(t.tick_jobs, t.tick_jobs + t.nticks);
  auto result    = to_cpp(t.simulation);
  trace.schedule = std::move(result.schedule);
  trace.work     = result.work;
  return trace;
}
graphics::RPlot plot_rt_schedule(const std::vector<RTTask>& tasks, const RTScheduleResult& schedule) {
  auto plot = graphics::RPlot::create();
  {
    graphics::detail::Builder b(plot);
    base::check(datamunge_algorithms_plot_rt_schedule(
        b.c(), c(tasks), tasks.size(), reinterpret_cast<const datamunge_algorithms_RTSlice*>(schedule.timeline.data()),
        schedule.timeline.size()));
  }
  return plot;
}
} // namespace datamunge::algorithms
