/// @file shortest_first.cpp
/// @brief C++ API over the C implementation (datamunge/algorithms/shortest_first.h).
#include <datamunge/algorithms/shortest_first.h>
#include <datamunge/algorithms/shortest_first.hpp>
#include <datamunge/base/bridge.hpp>
/// @brief Canonical checked native producers and owned algorithm values.
namespace datamunge::algorithms {
/// @brief Helpers for shortest_first.cpp.
namespace {
/// @brief C signature of the four producers.
using Producer = datamunge_status (*)(
    const datamunge_algorithms_SchedProcess*,
    std::size_t,
    datamunge_algorithms_ShortestFirstOptions,
    datamunge_algorithms_ShortestFirstRun*);
/// @brief Runs a C producer and converts (and releases) its run.
/// @param fn The producer.
/// @param p Input rows.
/// @param o Caps.
/// @return Owned C++ run.
ShortestFirstRun run(Producer fn, const std::vector<SchedProcess>& p, const ShortestFirstOptions& o) {
  std::vector<datamunge_algorithms_SchedProcess> rows;
  rows.reserve(p.size());
  for (const auto& x : p)
    rows.push_back({x.id, x.arrival, x.burst});
  struct Owner {
    datamunge_algorithms_ShortestFirstRun c{};
    ~Owner() { datamunge_algorithms_ShortestFirstRun_free(&c); }
  } owner;
  base::check(fn(rows.data(), rows.size(), {o.max_processes, o.max_comparisons, o.max_records}, &owner.c));
  const auto&      c = owner.c;
  ShortestFirstRun r;
  r.schedule.metrics.reserve(c.schedule.metric_count);
  for (std::size_t i = 0; i < c.schedule.metric_count; ++i) {
    const auto& m = c.schedule.metrics[i];
    r.schedule.metrics.push_back({m.id, m.completion, m.turnaround, m.waiting});
  }
  r.schedule.gantt.reserve(c.schedule.gantt_count);
  for (std::size_t i = 0; i < c.schedule.gantt_count; ++i) {
    const auto& g = c.schedule.gantt[i];
    r.schedule.gantt.push_back({g.id, g.start, g.end});
  }
  r.schedule.avg_waiting    = c.schedule.avg_waiting;
  r.schedule.avg_turnaround = c.schedule.avg_turnaround;
  r.scans                   = c.scans;
  r.dispatches              = c.dispatches;
  r.preemptions             = c.preemptions;
  r.decisions.reserve(c.decision_count);
  for (std::size_t k = 0; k < c.decision_count; ++k) {
    const auto& d = c.decisions[k];
    const int*  v = c.remaining_values + k * c.process_count;
    r.decisions.push_back(
        {d.time, d.end, d.idle, d.id, c.process_count ? std::vector<int>(v, v + c.process_count) : std::vector<int>{}});
  }
  return r;
}
} // namespace
ShortestFirstRun shortest_job_next_run(
    const std::vector<SchedProcess>& p,
    const ShortestFirstOptions&      o) {
  return run(datamunge_algorithms_shortest_job_next_run, p, o);
}
ShortestFirstRun shortest_job_next_trace(
    const std::vector<SchedProcess>& p,
    const ShortestFirstOptions&      o) {
  return run(datamunge_algorithms_shortest_job_next_trace, p, o);
}
ShortestFirstRun shortest_remaining_time_run(
    const std::vector<SchedProcess>& p,
    const ShortestFirstOptions&      o) {
  return run(datamunge_algorithms_shortest_remaining_time_run, p, o);
}
ShortestFirstRun shortest_remaining_time_trace(
    const std::vector<SchedProcess>& p,
    const ShortestFirstOptions&      o) {
  return run(datamunge_algorithms_shortest_remaining_time_trace, p, o);
}
ScheduleResult shortest_job_next(const std::vector<SchedProcess>& p) {
  return shortest_job_next_run(p).schedule;
}
ScheduleResult shortest_remaining_time(const std::vector<SchedProcess>& p) {
  return shortest_remaining_time_run(p).schedule;
}
} // namespace datamunge::algorithms
