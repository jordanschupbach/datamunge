/// @file exact_cover.cpp
/// @brief C++ ownership adapters for Algorithm X, mesh witnesses, and domino diagrams.
#include <datamunge/algorithms/exact_cover.h>

#include <datamunge/algorithms/exact_cover.hpp>
#include <datamunge/base/bridge.hpp>

#include "../plot/detail/diagram.hpp"

namespace datamunge::algorithms {
namespace {

using Rows          = std::vector<std::vector<int>>;
using NativeOutcome = datamunge_algorithms_ExactCoverOutcome;
using NativeProblem = datamunge_algorithms_DominoCoverProblem;

static_assert(
    static_cast<int>(ExactCoverEvent::choose_column) == DATAMUNGE_EXACT_COVER_CHOOSE_COLUMN);
static_assert(static_cast<int>(ExactCoverEvent::select_row) == DATAMUNGE_EXACT_COVER_SELECT_ROW);
static_assert(
    static_cast<int>(ExactCoverEvent::unselect_row) == DATAMUNGE_EXACT_COVER_UNSELECT_ROW);
static_assert(static_cast<int>(ExactCoverEvent::dead_end) == DATAMUNGE_EXACT_COVER_DEAD_END);
static_assert(static_cast<int>(ExactCoverEvent::solution) == DATAMUNGE_EXACT_COVER_SOLUTION);
static_assert(static_cast<int>(ExactCoverEvent::finished) == DATAMUNGE_EXACT_COVER_FINISHED);

/// @brief Borrow the original incidence rows in caller order.
std::vector<datamunge_algorithms_ExactCoverRow> row_views(const Rows& rows) {
  std::vector<datamunge_algorithms_ExactCoverRow> result;
  result.reserve(rows.size());
  for (const auto& row : rows)
    result.push_back({row.data(), row.size()});
  return result;
}

/// @brief Make a C++ owner of a native integer sequence, including zero entries.
std::vector<int> copy(const int* data, std::size_t count) {
  if (!count)
    return {};
  return {data, data + count};
}

/// @brief Copy the actual verdict and work into the existing C++ records.
ExactCoverOutcome outcome(const NativeOutcome& o) {
  const auto& w = o.work;
  return {
      {o.solved, copy(o.rows, o.row_count)},
      {w.search_entries,
       w.column_scans,
       w.row_attempts,
       w.row_restorations,
       w.dead_ends,
       w.covers,
       w.uncovers,
       w.header_link_writes,
       w.data_link_writes,
       w.column_size_updates,
       w.maximum_depth}};
}

/// @brief Borrow original inputs until the native quota admits their copy.
struct Capture {
  const Rows&      rows;
  ExactCoverTrace& trace;
};

/// @brief Copy the built or fully restored mesh in original node order.
datamunge_status capture_mesh(
    void*                                      user,
    const datamunge_algorithms_ExactCoverNode* nodes,
    std::size_t                                count,
    bool                                       final) noexcept {
  return base::guard([&] {
    auto& capture = *static_cast<Capture*>(user);
    if (!final)
      capture.trace.input_rows = capture.rows;
    auto& out = final ? capture.trace.final_nodes : capture.trace.initial_nodes;
    out.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
      const auto& n = nodes[i];
      out.push_back({n.left, n.right, n.up, n.down, n.column, n.row, n.size});
    }
  });
}

/// @brief Retain one actual live search event.
datamunge_status capture_step(
    void*                                      user,
    const datamunge_algorithms_ExactCoverStep* step) noexcept {
  return base::guard([&] {
    auto& steps = static_cast<Capture*>(user)->trace.steps;
    if (steps.size() == steps.max_size())
      throw std::length_error("exact-cover event container exceeded");
    steps.push_back(
        {static_cast<ExactCoverEvent>(step->kind),
         step->depth,
         step->column,
         step->row,
         copy(step->column_sizes, step->columns),
         copy(step->partial_rows, step->depth)});
  });
}
} // namespace

std::size_t exact_cover_node_count(int columns, std::size_t rows, std::size_t nonzeros) {
  std::size_t count{};
  base::check(datamunge_algorithms_exact_cover_node_count(columns, rows, nonzeros, &count));
  if (rows > Rows{}.max_size())
    throw std::length_error("exact-cover node/row/container geometry exceeded");
  return count;
}

ExactCoverOutcome exact_cover_work(int columns, const Rows& rows) {
  const auto    borrowed = row_views(rows);
  NativeOutcome native{};
  base::check(datamunge_algorithms_exact_cover(
      columns, borrowed.data(), borrowed.size(), nullptr, &native));
  const base::Handle<NativeOutcome, datamunge_algorithms_ExactCoverOutcome_free> owner(&native);
  return outcome(native);
}

ExactCoverResult exact_cover(int columns, const Rows& rows) {
  return exact_cover_work(columns, rows).result;
}

ExactCoverTrace exact_cover_trace(int columns, const Rows& rows, std::size_t max_entries) {
  const auto      borrowed = row_views(rows);
  ExactCoverTrace trace;
  trace.num_columns = columns;
  Capture                                       capture{rows, trace};
  const datamunge_algorithms_ExactCoverObserver observer{
      &capture, capture_mesh, capture_step, max_entries};
  NativeOutcome native{};
  base::check(datamunge_algorithms_exact_cover(
      columns, borrowed.data(), borrowed.size(), &observer, &native));
  const base::Handle<NativeOutcome, datamunge_algorithms_ExactCoverOutcome_free> owner(&native);
  trace.outcome          = outcome(native);
  trace.captured_entries = native.captured_entries;
  return trace;
}

DominoCoverProblem domino_exact_cover(int height, int width) {
  NativeProblem native{};
  base::check(datamunge_algorithms_domino_exact_cover(height, width, &native));
  const base::Handle<NativeProblem, datamunge_algorithms_DominoCoverProblem_free> owner(&native);
  DominoCoverProblem                                                              out;
  out.board_rows    = height;
  out.board_columns = width;
  out.num_columns   = native.num_columns;
  out.placements.reserve(native.count);
  for (std::size_t i = 0; i < native.count; ++i) {
    const auto& row = native.placements[i];
    out.placements.push_back(copy(row.data, row.count));
  }
  return out;
}

graphics::Diagram domino_tiling_diagram(
    const DominoCoverProblem& problem,
    const ExactCoverResult&   result,
    double                    unit_pixels,
    double                    max_width,
    std::size_t               max_cells) {
  const auto              rows    = row_views(problem.placements);
  datamunge_plot_Diagram* diagram = nullptr;
  base::check(datamunge_algorithms_domino_tiling_diagram(
      problem.board_rows,
      problem.board_columns,
      problem.num_columns,
      rows.data(),
      rows.size(),
      result.solved,
      result.rows.data(),
      result.rows.size(),
      unit_pixels,
      max_width,
      max_cells,
      &diagram));
  return graphics::DiagramAccess::adopt(diagram);
}

} // namespace datamunge::algorithms
