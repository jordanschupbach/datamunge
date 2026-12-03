/// @file marching_squares.cpp
/// @brief C++ wrapper over the C marching squares producer (datamunge/algorithms/marching_squares.h).
#include <datamunge/algorithms/marching_squares.h>
#include <datamunge/algorithms/marching_squares.hpp>
#include <datamunge/base/bridge.hpp>
#include <stdexcept>
namespace datamunge::algorithms {
namespace {
/// @brief Row-major copy of a rectangular grid.
struct Flat {
  std::vector<double> data;    ///< Values.
  std::size_t         rows{0}; ///< Rows.
  std::size_t         cols{0}; ///< Columns.
};
/// @brief Flattens @p grid, reproducing the original row-by-row validation order for ragged grids.
Flat flatten(const std::vector<std::vector<double>>& grid, double iso, MarchingSaddleConnectivity rule) {
  Flat f;
  f.rows = grid.size();
  f.cols = f.rows ? grid.front().size() : 0;
  for (std::size_t r = 0; r < f.rows; ++r) {
    if (grid[r].size() != f.cols) {
      base::check(datamunge_algorithms_marching_squares_validate(f.data.data(), r, f.cols, iso, static_cast<int>(rule)));
      throw std::invalid_argument("Marching squares: ragged grid");
    }
    f.data.insert(f.data.end(), grid[r].begin(), grid[r].end());
  }
  return f;
}
/// @brief Copies a C analysis.
MarchingSquaresAnalysis from_c(const datamunge_algorithms_MarchingSquaresAnalysis& a) {
  MarchingSquaresAnalysis out;
  out.segments.reserve(a.segment_count);
  for (std::size_t k = 0; k < a.segment_count; ++k)
    out.segments.push_back({a.segments[k].v[0], a.segments[k].v[1], a.segments[k].v[2], a.segments[k].v[3]});
  out.work = {a.work.cells, a.work.classifications, a.work.interpolations, a.work.saddle_cells, a.work.segments};
  return out;
}
/// @brief Rebuilds a nested grid.
std::vector<std::vector<double>> unflatten(const double* p, std::size_t rows, std::size_t cols) {
  std::vector<std::vector<double>> out(rows);
  for (std::size_t r = 0; r < rows; ++r)
    out[r].assign(p + r * cols, p + (r + 1) * cols);
  return out;
}
} // namespace
std::vector<ContourSegment> marching_squares(
    const std::vector<std::vector<double>>& grid,
    double                                  iso) {
  return marching_squares_analyze(grid, iso, MarchingSaddleConnectivity::AboveDisconnected).segments;
}
MarchingSquaresAnalysis marching_squares_analyze(
    const std::vector<std::vector<double>>& grid,
    double                                  iso,
    MarchingSaddleConnectivity              connectivity) {
  const auto f = flatten(grid, iso, connectivity);
  struct Owner {
    datamunge_algorithms_MarchingSquaresAnalysis a{};
    ~Owner() { datamunge_algorithms_MarchingSquaresAnalysis_free(&a); }
  } o;
  base::check(datamunge_algorithms_marching_squares_analyze(
      f.data.data(), f.rows, f.cols, iso, static_cast<int>(connectivity), &o.a));
  return from_c(o.a);
}
MarchingSquaresTrace marching_squares_trace(
    const std::vector<std::vector<double>>& grid,
    double                                  iso,
    MarchingSaddleConnectivity              connectivity,
    std::size_t                             max_entries) {
  const auto f = flatten(grid, iso, connectivity);
  struct Owner {
    datamunge_algorithms_MarchingSquaresTrace t{};
    ~Owner() { datamunge_algorithms_MarchingSquaresTrace_free(&t); }
  } o;
  base::check(datamunge_algorithms_marching_squares_trace(
      f.data.data(), f.rows, f.cols, iso, static_cast<int>(connectivity), max_entries, &o.t));
  MarchingSquaresTrace t;
  t.grid         = unflatten(o.t.grid, f.rows, f.rows ? f.cols : 0);
  t.iso          = o.t.iso;
  t.connectivity = static_cast<MarchingSaddleConnectivity>(o.t.connectivity);
  t.cells.reserve(o.t.cell_count);
  for (std::size_t k = 0; k < o.t.cell_count; ++k) {
    const auto&  c = o.t.cells[k];
    MarchingCell cell{c.row, c.column, {c.values[0], c.values[1], c.values[2], c.values[3]}, c.case_index,
                      {c.crossed[0], c.crossed[1], c.crossed[2], c.crossed[3]}, {}, c.segment_begin, c.segment_end};
    for (unsigned e = 0; e < 4; ++e)
      cell.points[e] = {c.points[e][0], c.points[e][1]};
    t.cells.push_back(cell);
  }
  t.crossings.reserve(o.t.crossing_count);
  for (std::size_t k = 0; k < o.t.crossing_count; ++k) {
    const auto& x = o.t.crossings[k];
    t.crossings.push_back({x.row, x.column, x.edge, x.first_value, x.second_value, x.fraction,
                           {x.point[0], x.point[1]}, x.scaled});
  }
  t.analysis         = from_c(o.t.analysis);
  t.captured_entries = o.t.captured_entries;
  return t;
}
MarchingRadialStudy marching_radial_study(std::size_t size, double radius) {
  struct Owner {
    datamunge_algorithms_MarchingRadialStudy s{};
    ~Owner() { datamunge_algorithms_MarchingRadialStudy_free(&s); }
  } o;
  base::check(datamunge_algorithms_marching_radial_study(size, radius, &o.s));
  MarchingRadialStudy out;
  out.grid    = unflatten(o.s.grid, o.s.size, o.s.size);
  out.contour = from_c(o.s.contour);
  out.midpoint_errors.assign(o.s.midpoint_errors, o.s.midpoint_errors + o.s.contour.segment_count);
  out.mean_midpoint_error    = o.s.mean_midpoint_error;
  out.maximum_midpoint_error = o.s.maximum_midpoint_error;
  return out;
}
} // namespace datamunge::algorithms
