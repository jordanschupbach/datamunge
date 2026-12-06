/// @file warnsdorff.cpp
/// @brief C++ ownership, DataFrame, and plot adapters for native knight-tour diagnostics.
#include <datamunge/algorithms/warnsdorff.h>

#include <datamunge/algorithms/warnsdorff.hpp>
#include <datamunge/base/bridge.hpp>

#include "../plot/detail/builder.hpp"

namespace datamunge::algorithms {
namespace {

using Cell          = datamunge_algorithms_KnightCell;
using NativeAttempt = datamunge_algorithms_WarnsdorffAttempt;
using Step          = datamunge_algorithms_WarnsdorffStep;
using Stats         = datamunge_algorithms_WarnsdorffStats;
using Frame         = dstruct::DataFrame;
using Names         = std::vector<std::string>;
using AttemptOwner  = base::Handle<NativeAttempt, datamunge_algorithms_WarnsdorffAttempt_free>;

/// @brief Copy C++ coordinates without assuming an ABI layout for std::pair.
std::vector<Cell> cells(const WarnsdorffAttempt& attempt) {
  std::vector<Cell> result;
  result.reserve(attempt.path.size());
  for (const auto& [row, column] : attempt.path)
    result.push_back({row, column});
  return result;
}

/// @brief Retain a native path in the public C++ representation.
std::vector<std::pair<int, int>> copy_path(const NativeAttempt& attempt) {
  std::vector<std::pair<int, int>> result;
  result.reserve(attempt.stats.visited_cells);
  for (std::size_t i = 0; i < attempt.stats.visited_cells; ++i)
    result.emplace_back(attempt.path[i].row, attempt.path[i].column);
  return result;
}

/// @brief Retain each actual greedy decision.
datamunge_status record_step(void* user, const Step* step) noexcept {
  return base::guard([&] { static_cast<std::vector<Step>*>(user)->push_back(*step); });
}

/// @brief Retain each actual start result.
datamunge_status record_start(void* user, const Stats* stats) noexcept {
  return base::guard([&] { static_cast<std::vector<Stats>*>(user)->push_back(*stats); });
}

/// @brief Assemble the existing decision table from actual native records.
Frame trace_table(const std::vector<Step>& steps) {
  std::vector<double> index, row, column, legal, minimum, ties, selected_row, selected_column;
  Names               action;
  for (const auto& s : steps) {
    index.push_back(s.step);
    row.push_back(s.current.row);
    column.push_back(s.current.column);
    legal.push_back(s.legal_moves);
    minimum.push_back(s.minimum_degree);
    ties.push_back(s.ties);
    selected_row.push_back(s.selected.row);
    selected_column.push_back(s.selected.column);
    action.push_back(s.selected.row < 0 ? "stuck" : "move");
  }
  Frame out;
  out.add_column("step", index);
  out.add_column("row", row);
  out.add_column("column", column);
  out.add_column("legal_moves", legal);
  out.add_column("minimum_degree", minimum);
  out.add_column("ties", ties);
  out.add_column("selected_row", selected_row);
  out.add_column("selected_column", selected_column);
  out.add_column("action", action);
  return out;
}

/// @brief Assemble the existing row-major path table from the native attempt.
Frame path_table(const NativeAttempt& attempt, int columns) {
  std::vector<double> index, row, column, row_major;
  for (std::size_t i = 0; i < attempt.stats.visited_cells; ++i) {
    const auto p = attempt.path[i];
    index.push_back(i);
    row.push_back(p.row);
    column.push_back(p.column);
    row_major.push_back(datamunge_algorithms_knight_cell_index(columns, p));
  }
  Frame out;
  out.add_column("step", index);
  out.add_column("row", row);
  out.add_column("column", column);
  out.add_column("row_major_index", row_major);
  return out;
}

/// @brief Own the native grid permutation and borrow the resolved frame columns.
struct Grid {
  base::CBuffer<std::size_t>                order;
  std::vector<datamunge_dstruct_ColumnView> columns;
};

/// @brief Check path and names natively, then resolve numeric frame columns in schema order.
Grid grid(const Frame& data, const Names& names, const WarnsdorffAttempt& attempt) {
  const auto                  native = cells(attempt);
  std::vector<datamunge_text> borrowed;
  borrowed.reserve(names.size());
  for (const auto& name : names)
    borrowed.push_back(base::text(name));
  std::size_t* order = nullptr;
  base::check(datamunge_algorithms_knight_grid_permutation(
      {attempt.rows, attempt.columns, native.data(), native.size()},
      borrowed.data(),
      borrowed.size(),
      &order));
  Grid result{base::CBuffer<std::size_t>(order), {}};
  result.columns.reserve(names.size());
  for (const auto& name : names) {
    const auto& col = data.get_column(name);
    result.columns.push_back({0, col.size(), col.values().data(), nullptr, col.validity().data()});
  }
  return result;
}

} // namespace

WarnsdorffAttempt
warnsdorff_attempt(int rows, int columns, int start_row, int start_column, std::size_t max_cells) {
  std::vector<Step> steps;
  NativeAttempt     native{};
  base::check(datamunge_algorithms_warnsdorff_attempt(
      rows, columns, {start_row, start_column}, max_cells, record_step, &steps, &native));
  const AttemptOwner owner(&native);
  const auto&        s = native.stats;
  return {
      rows,
      columns,
      s.completed,
      s.closed,
      copy_path(native),
      trace_table(steps),
      path_table(native, columns),
      s.candidate_probes,
      s.degree_probes};
}

std::vector<std::pair<int, int>>
warnsdorff_knight_tour(int rows, int columns, int start_row, int start_column) {
  NativeAttempt native{};
  base::check(datamunge_algorithms_warnsdorff_attempt(
      rows, columns, {start_row, start_column}, SIZE_MAX, nullptr, nullptr, &native));
  const AttemptOwner owner(&native);
  if (!native.stats.completed)
    return {};
  return copy_path(native);
}

Frame warnsdorff_start_profile(int rows, int columns, std::size_t max_starts) {
  std::vector<Stats> stats;
  base::check(datamunge_algorithms_warnsdorff_start_profile(
      rows, columns, max_starts, record_start, &stats));
  std::vector<double> sr, sc, colour, visited, complete, closed, candidates, degrees;
  for (const auto& s : stats) {
    sr.push_back(s.start.row);
    sc.push_back(s.start.column);
    colour.push_back(s.colour);
    visited.push_back(s.visited_cells);
    complete.push_back(s.completed);
    closed.push_back(s.closed);
    candidates.push_back(s.candidate_probes);
    degrees.push_back(s.degree_probes);
  }
  Frame out;
  out.add_column("start_row", sr);
  out.add_column("start_column", sc);
  out.add_column("colour", colour);
  out.add_column("visited_cells", visited);
  out.add_column("completed", complete);
  out.add_column("closed", closed);
  out.add_column("candidate_probes", candidates);
  out.add_column("degree_probes", degrees);
  return out;
}

graphics::RPlot
plot_knight_tour(const WarnsdorffAttempt& attempt, bool annotate, std::size_t max_cells) {
  const auto                native = cells(attempt);
  auto                      plot   = graphics::RPlot::create();
  graphics::detail::Builder builder(plot);
  base::check(datamunge_algorithms_plot_knight_tour(
      {attempt.rows, attempt.columns, native.data(), native.size()},
      annotate,
      max_cells,
      builder.c()));
  return plot;
}

Frame knight_tour_grid_values(
    const Frame&             data,
    std::size_t              image_row,
    const Names&             predictors,
    const WarnsdorffAttempt& attempt) {
  const auto          native = grid(data, predictors, attempt);
  const auto          n      = native.columns.size();
  std::vector<double> values(n), toured(n);
  base::check(datamunge_algorithms_knight_grid_read_row(
      native.columns.data(), n, image_row, data.nrows(), values.data()));
  datamunge_algorithms_knight_grid_tour_values(values.data(), native.order.get(), n, toured.data());
  std::vector<double> step, row, column;
  for (std::size_t i = 0; i < n; ++i) {
    step.push_back(i);
    row.push_back(attempt.path[i].first);
    column.push_back(attempt.path[i].second);
  }
  Frame out;
  out.add_column("step", step);
  out.add_column("tour_row", row);
  out.add_column("tour_column", column);
  out.add_column("row_major_value", values);
  out.add_column("tour_value", toured);
  return out;
}

Frame knight_tour_grid_summary(
    const Frame&             data,
    const Names&             predictors,
    const WarnsdorffAttempt& attempt) {
  const auto          native = grid(data, predictors, attempt);
  const auto          n      = native.columns.size();
  std::vector<double> values(n);
  std::vector<double> image, sum, tour_sum, difference, variation, tour_variation;
  for (std::size_t r = 0; r < data.nrows(); ++r) {
    base::check(datamunge_algorithms_knight_grid_read_row(
        native.columns.data(), n, r, data.nrows(), values.data()));
    datamunge_algorithms_KnightGridSummary s{};
    base::check(datamunge_algorithms_knight_grid_summary(values.data(), native.order.get(), n, &s));
    image.push_back(r);
    sum.push_back(s.sum);
    tour_sum.push_back(s.tour_sum);
    difference.push_back(s.difference);
    variation.push_back(s.variation);
    tour_variation.push_back(s.tour_variation);
  }
  Frame out;
  out.add_column("image_row", image);
  out.add_column("value_sum", sum);
  out.add_column("tour_sum", tour_sum);
  out.add_column("sum_difference", difference);
  out.add_column("row_major_variation", variation);
  out.add_column("tour_variation", tour_variation);
  return out;
}

} // namespace datamunge::algorithms
