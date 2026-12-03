/// @file hungarian.cpp
/// @brief C++ API over the C implementation (datamunge/algorithms/hungarian.h).
#include <datamunge/algorithms/hungarian.h>
#include <datamunge/algorithms/hungarian.hpp>
#include <datamunge/base/bridge.hpp>
namespace datamunge::algorithms {
namespace {
struct Rows {
  std::vector<const double*> pointers;
  std::vector<std::size_t>   sizes;
  explicit Rows(const std::vector<std::vector<double>>& v) {
    pointers.reserve(v.size());
    sizes.reserve(v.size());
    for (const auto& row : v) {
      pointers.push_back(row.data());
      sizes.push_back(row.size());
    }
  }
};
AssignmentRun take(const datamunge_algorithms_AssignmentRun& c) {
  AssignmentRun r;
  r.result.assignment.assign(c.assignment, c.assignment + c.n);
  r.result.cost = c.cost;
  r.row_potentials.assign(c.row_potentials, c.row_potentials + c.n);
  r.column_potentials.assign(c.column_potentials, c.column_potentials + c.n);
  r.work.slack_evaluations = c.work.slack_evaluations;
  r.work.reprices          = c.work.reprices;
  r.work.potential_pairs   = c.work.potential_pairs;
  r.work.path_writes       = c.work.path_writes;
  return r;
}
} // namespace
AssignmentResult hungarian(const std::vector<std::vector<double>>& cost) {
  return hungarian_run(cost, {0, 0}).result;
}
AssignmentRun hungarian_run(
    const std::vector<std::vector<double>>& cost,
    AssignmentOptions                       options) {
  const Rows rows(cost);
  datamunge_algorithms_AssignmentRun c{};
  base::check(datamunge_algorithms_hungarian_run(rows.pointers.data(), rows.sizes.data(), cost.size(),
                                                 {options.max_input_cells, options.max_history_entries}, &c));
  base::Handle<datamunge_algorithms_AssignmentRun, datamunge_algorithms_AssignmentRun_free> owned(&c);
  return take(c);
}
AssignmentTrace hungarian_trace(
    const std::vector<std::vector<double>>& cost,
    AssignmentOptions                       options) {
  const Rows rows(cost);
  datamunge_algorithms_AssignmentTrace c{};
  base::check(datamunge_algorithms_hungarian_trace(rows.pointers.data(), rows.sizes.data(), cost.size(),
                                                   {options.max_input_cells, options.max_history_entries}, &c));
  base::Handle<datamunge_algorithms_AssignmentTrace, datamunge_algorithms_AssignmentTrace_free> owned(&c);
  AssignmentTrace out;
  out.costs           = cost;
  out.run             = take(c.run);
  const std::size_t n = c.run.n;
  out.events.reserve(c.event_count);
  for (std::size_t k = 0; k < c.event_count; ++k) {
    const auto&     x = c.events[k];
    AssignmentEvent e;
    e.kind           = static_cast<AssignmentEventKind>(x.kind);
    e.introduced_row = x.introduced_row;
    e.expanded_row   = x.expanded_row;
    e.next_column    = x.next_column;
    e.delta          = x.delta;
    e.row_potentials.assign(c.event_row_potentials + k * n, c.event_row_potentials + (k + 1) * n);
    e.column_potentials.assign(c.event_column_potentials + k * n, c.event_column_potentials + (k + 1) * n);
    e.column_to_row.assign(c.event_column_to_row + k * n, c.event_column_to_row + (k + 1) * n);
    e.reached_columns.assign(c.event_reached_columns + k * n, c.event_reached_columns + (k + 1) * n);
    out.events.push_back(std::move(e));
  }
  return out;
}
} // namespace datamunge::algorithms
