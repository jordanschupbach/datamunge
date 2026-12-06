/// @file schensted.cpp
/// @brief C++ ownership and diagram adapters for native row insertion.
#include <datamunge/algorithms/schensted.h>

#include <datamunge/algorithms/schensted.hpp>

#include "../plot/detail/diagram.hpp"

namespace datamunge::algorithms {
namespace {

using Native = datamunge_algorithms_SchenstedRun;

/// @brief Copy a history slice, including an empty before-row snapshot.
std::vector<int> row(const int* data, std::size_t begin, std::size_t count) {
  if (!count)
    return {};
  return {data + begin, data + begin + count};
}

/// @brief Run the native algorithm and give its actual tableaux and observations C++ ownership.
SchenstedRun
produce(const std::vector<int>& values, const SchenstedOptions& options, bool capture) {
  const datamunge_algorithms_SchenstedOptions limits{
      options.max_values, options.max_comparisons, options.max_trace_entries};
  Native native{};
  base::check(
      datamunge_algorithms_schensted(values.data(), values.size(), &limits, capture, &native));
  const base::Handle<Native, datamunge_algorithms_SchenstedRun_free> owner(&native);
  SchenstedRun                                                       out;
  out.comparisons = native.comparisons;
  out.bumps       = native.bumps;
  out.appends     = native.appends;
  out.tableau.p.reserve(native.row_count);
  out.tableau.q.reserve(native.row_count);
  for (std::size_t i = 0; i < native.row_count; ++i) {
    const auto begin = native.row_offsets[i], count = native.row_offsets[i + 1] - begin;
    out.tableau.p.push_back(row(native.p, begin, count));
    out.tableau.q.push_back(row(native.q, begin, count));
  }
  out.steps.reserve(native.step_count);
  for (std::size_t i = 0; i < native.step_count; ++i) {
    const auto& step = native.steps[i];
    out.steps.push_back(
        {step.input_index,
         step.row,
         step.column,
         step.carried,
         step.bumped,
         step.outgoing,
         step.comparisons,
         row(native.history, step.before, step.before_size),
         row(native.history, step.after, step.after_size)});
  }
  return out;
}

/// @brief Borrow a partition without copying its cells.
struct Rows {
  std::vector<const int*>  values;
  std::vector<std::size_t> lengths;

  explicit Rows(const std::vector<std::vector<int>>& rows) {
    values.reserve(rows.size());
    lengths.reserve(rows.size());
    for (const auto& row : rows) {
      values.push_back(row.data());
      lengths.push_back(row.size());
    }
  }
};

} // namespace

SchenstedRun schensted_run(const std::vector<int>& values, const SchenstedOptions& options) {
  return produce(values, options, false);
}

SchenstedRun schensted_trace(const std::vector<int>& values, const SchenstedOptions& options) {
  return produce(values, options, true);
}

YoungTableaux rsk_insert(const std::vector<int>& values) {
  return produce(values, {}, false).tableau;
}

graphics::Diagram schensted_diagram(const YoungTableaux& tableau, std::size_t max_cells) {
  const Rows              p(tableau.p), q(tableau.q);
  datamunge_plot_Diagram* diagram = nullptr;
  base::check(datamunge_algorithms_schensted_diagram(
      p.values.data(),
      p.lengths.data(),
      p.values.size(),
      q.values.data(),
      q.lengths.data(),
      q.values.size(),
      max_cells,
      &diagram));
  return graphics::DiagramAccess::adopt(diagram);
}

} // namespace datamunge::algorithms
