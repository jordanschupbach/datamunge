/// @file flood_fill.cpp
/// @brief C++ API over the C implementation (datamunge/algorithms/flood_fill.h).
#include <datamunge/algorithms/flood_fill.h>
#include <datamunge/algorithms/flood_fill.hpp>
#include <datamunge/base/bridge.hpp>

namespace datamunge::algorithms {
namespace {
namespace b = datamunge::base;

FloodFillNeighbor convert(const datamunge_algorithms_FloodFillNeighbor& n) {
  return {n.direction, n.in_bounds, n.row, n.col};
}

FloodFillWork convert(const datamunge_algorithms_FloodFillWork& w) {
  FloodFillWork out;
  out.rows                = w.rows;
  out.cols                = w.cols;
  out.cells               = w.cells;
  out.seed_row            = w.seed_row;
  out.seed_col            = w.seed_col;
  out.target              = w.target;
  out.has_target          = w.has_target;
  out.new_value           = w.new_value;
  out.stop                = static_cast<FloodFillStop>(w.stop);
  out.filled              = w.filled;
  out.discovered          = w.discovered;
  out.neighbor_slots      = w.neighbor_slots;
  out.in_bounds_neighbors = w.in_bounds_neighbors;
  out.accepted_neighbors  = w.accepted_neighbors;
  out.peak_stack          = w.peak_stack;
  return out;
}

std::vector<std::vector<int>> nested(const int* data, std::size_t rows, std::size_t cols) {
  std::vector<std::vector<int>> out;
  out.reserve(rows);
  for (std::size_t i = 0; i < rows; ++i) out.emplace_back(data + i * cols, data + (i + 1) * cols);
  return out;
}

/// @brief Owns a C trace for the duration of the conversion.
struct TraceOwner {
  datamunge_algorithms_FloodFillTrace t{};
  ~TraceOwner() { datamunge_algorithms_FloodFillTrace_free(&t); }
};
} // namespace

FloodFillNeighborhood flood_fill_neighborhood(
    std::size_t rows,
    std::size_t cols,
    std::size_t row,
    std::size_t col,
    bool        eight) noexcept {
  const auto            c = datamunge_algorithms_flood_fill_neighborhood(rows, cols, row, col, eight);
  FloodFillNeighborhood n;
  n.count = c.count;
  for (std::size_t k = 0; k < c.count; ++k) n.candidates[k] = convert(c.candidates[k]);
  return n;
}

FloodFillWork flood_fill_work(
    std::vector<std::vector<int>>& grid,
    std::size_t                    sr,
    std::size_t                    sc,
    int                            value,
    bool                           eight) {
  std::vector<int*>        rows;
  std::vector<std::size_t> widths;
  rows.reserve(grid.size());
  widths.reserve(grid.size());
  for (auto& row : grid) {
    rows.push_back(row.data());
    widths.push_back(row.size());
  }
  datamunge_algorithms_FloodFillWork w{};
  b::check(datamunge_algorithms_flood_fill_work(rows.data(), widths.data(), grid.size(), sr, sc, value, eight, &w));
  return convert(w);
}

std::size_t flood_fill(
    std::vector<std::vector<int>>& grid,
    std::size_t                    sr,
    std::size_t                    sc,
    int                            value,
    bool                           eight) {
  return flood_fill_work(grid, sr, sc, value, eight).filled;
}

FloodFillTrace flood_fill_trace(
    const std::vector<std::vector<int>>& grid,
    std::size_t                          sr,
    std::size_t                          sc,
    int                                  value,
    bool                                 eight,
    std::size_t                          cap) {
  std::vector<const int*>  rows;
  std::vector<std::size_t> widths;
  rows.reserve(grid.size());
  widths.reserve(grid.size());
  for (const auto& row : grid) {
    rows.push_back(row.data());
    widths.push_back(row.size());
  }
  TraceOwner o;
  b::check(datamunge_algorithms_flood_fill_trace(rows.data(), widths.data(), grid.size(), sr, sc, value, eight, cap,
                                                 &o.t));
  const auto&    t = o.t;
  FloodFillTrace out;
  out.work   = convert(t.work);
  out.input  = nested(t.input, t.work.rows, t.work.cols);
  out.output = nested(t.output, t.work.rows, t.work.cols);
  out.visits.reserve(t.visit_count);
  for (std::size_t i = 0; i < t.visit_count; ++i) {
    const auto& v = t.visits[i];
    out.visits.push_back({v.row, v.col, v.stack_after_pop, v.stack_after_scan, v.probe_begin, v.probe_end});
  }
  out.probes.reserve(t.probe_count);
  for (std::size_t i = 0; i < t.probe_count; ++i) {
    const auto& p = t.probes[i];
    out.probes.push_back({convert(p.location), p.value_before, p.accepted});
  }
  return out;
}

std::vector<std::vector<int>> flood_fill_example() {
  int data[DATAMUNGE_ALGORITHMS_FLOOD_FILL_EXAMPLE_ROWS * DATAMUNGE_ALGORITHMS_FLOOD_FILL_EXAMPLE_COLS];
  datamunge_algorithms_flood_fill_example(data);
  return nested(data, DATAMUNGE_ALGORITHMS_FLOOD_FILL_EXAMPLE_ROWS, DATAMUNGE_ALGORITHMS_FLOOD_FILL_EXAMPLE_COLS);
}
} // namespace datamunge::algorithms
