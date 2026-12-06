/// @file distance_transform.cpp
/// @brief C++ API over the C distance transforms (datamunge/geometry/distance_transform.h).
#include <datamunge/geometry/distance_transform.h>
#include <datamunge/geometry/distance_transform.hpp>

#include "../plot/detail/builder.hpp"
#include <datamunge/base/bridge.hpp>
#include <iomanip>
#include <locale>
#include <sstream>

namespace datamunge::geometry {
/// @brief Ownership, conversion and label formatting for the native distance transform.
namespace {
/// @brief C++ copy of C counters.
DistanceTransformWork convert(const datamunge_geometry_DistanceTransformWork& w) {
  return {w.lines,          w.input_values,  w.finite_candidates, w.intersections,    w.envelope_pushes,
          w.envelope_pops, w.selection_advances, w.evaluations, w.max_envelope_size};
}
/// @brief Row-major C matrix as rows of std::vector.
template <class T>
std::vector<std::vector<T>> matrix(const T* p, std::size_t rows, std::size_t columns) {
  std::vector<std::vector<T>> out(rows, std::vector<T>(columns));
  for (std::size_t r = 0; r < rows; ++r)
    for (std::size_t c = 0; c < columns; ++c) out[r][c] = p[r * columns + c];
  return out;
}
/// @brief Byte views of a mask's rows.
std::vector<datamunge_cvec_u8> views(const std::vector<std::vector<char>>& grid) {
  std::vector<datamunge_cvec_u8> out;
  out.reserve(grid.size());
  for (const auto& row : grid)
    out.push_back(datamunge_cvec_u8{reinterpret_cast<const std::uint8_t*>(row.data()), row.size(), 1});
  return out;
}
/// @brief Owner of a C grid transform.
struct GridOwner {
  datamunge_geometry_DistanceTransformTrace t{}; ///< Owned native field and intermediates.

  /// @brief Release the field and intermediates on success or failure.
  ~GridOwner() { datamunge_geometry_DistanceTransformTrace_free(&t); }
};
/// @brief Runs one grid transform mode.
void run(const std::vector<std::vector<char>>& grid, int mode, std::size_t max_cells, GridOwner& o) {
  const auto v = views(grid);
  base::check(datamunge_geometry_euclidean_distance_transform(v.data(), v.size(), mode, max_cells, &o.t));
}
/// @brief C++ field of a C grid transform with features.
EuclideanDistanceField field(const datamunge_geometry_DistanceTransformTrace& t) {
  EuclideanDistanceField f;
  f.distance = matrix(t.distance, t.rows, t.columns);
  f.squared_distance = matrix(t.squared_distance, t.rows, t.columns);
  f.nearest_row = matrix(t.nearest_row, t.rows, t.columns);
  f.nearest_column = matrix(t.nearest_column, t.rows, t.columns);
  return f;
}

/// @brief Preserve the C++ stream's locale-specific formatting for cell and legend distances.
datamunge_status localized_label(
    double value, int precision, bool fixed, datamunge_text_buffer* label, void*) {
  return base::guard([&] {
    std::ostringstream out;
    if (fixed)
      out << std::fixed;
    out << std::setprecision(precision) << value;
    const auto text = out.view();
    datamunge_text_append(label, datamunge_text_n(text.data(), text.size()));
  });
}
} // namespace

std::vector<double> squared_distance_transform_1d(const std::vector<double>& costs) {
  std::vector<double> out(costs.size());
  base::check(datamunge_geometry_squared_distance_transform_1d(costs.data(), costs.size(), out.data()));
  return out;
}

SquaredDistanceTrace squared_distance_transform_1d_trace(const std::vector<double>& costs, std::size_t max_samples) {
  datamunge_geometry_SquaredDistanceTrace t{};
  base::check(datamunge_geometry_squared_distance_transform_1d_trace(costs.data(), costs.size(), max_samples, &t));
  struct Owner {
    datamunge_geometry_SquaredDistanceTrace* p;
    ~Owner() { datamunge_geometry_SquaredDistanceTrace_free(p); }
  } owner{&t};
  SquaredDistanceTrace out;
  out.costs = costs;
  out.values.assign(t.values, t.values + t.n);
  out.nearest_index.assign(t.nearest_index, t.nearest_index + t.n);
  out.envelope_sites.assign(t.envelope_sites, t.envelope_sites + t.n_sites);
  out.breakpoints.assign(t.breakpoints, t.breakpoints + t.n_breakpoints);
  out.comparisons.reserve(t.n_comparisons);
  for (std::size_t k = 0; k < t.n_comparisons; ++k) {
    const auto& c = t.comparisons[k];
    out.comparisons.push_back({c.candidate, c.previous, c.intersection, c.previous_begin, c.removed});
  }
  out.work = convert(t.work);
  return out;
}

std::vector<std::vector<double>> euclidean_distance_transform(const std::vector<std::vector<char>>& grid) {
  GridOwner o;
  run(grid, DATAMUNGE_GEOMETRY_DT_DISTANCE, 0, o);
  return matrix(o.t.distance, o.t.rows, o.t.columns);
}

EuclideanDistanceField euclidean_distance_transform_features(const std::vector<std::vector<char>>& grid) {
  GridOwner o;
  run(grid, DATAMUNGE_GEOMETRY_DT_FEATURES, 0, o);
  return field(o.t);
}

DistanceTransformTrace euclidean_distance_transform_trace(const std::vector<std::vector<char>>& grid,
                                                          std::size_t max_cells) {
  GridOwner o;
  run(grid, DATAMUNGE_GEOMETRY_DT_TRACE, max_cells, o);
  DistanceTransformTrace out;
  out.result = field(o.t);
  out.column_squared = matrix(o.t.column_squared, o.t.rows, o.t.columns);
  out.column_nearest_row = matrix(o.t.column_nearest_row, o.t.rows, o.t.columns);
  out.work = convert(o.t.work);
  return out;
}

std::vector<std::vector<char>> distance_site_grid(std::size_t rows, std::size_t columns,
                                                  const std::vector<std::pair<std::size_t, std::size_t>>& sites,
                                                  std::size_t max_cells) {
  std::vector<std::size_t> flat;
  flat.reserve(2 * sites.size());
  for (const auto& [r, c] : sites) {
    flat.push_back(r);
    flat.push_back(c);
  }
  std::uint8_t* g = nullptr;
  base::check(datamunge_geometry_distance_site_grid(rows, columns, flat.data(), sites.size(), max_cells, &g));
  base::CBuffer<std::uint8_t> owned(g);
  std::vector<std::vector<char>> grid(rows, std::vector<char>(columns, 0));
  for (std::size_t r = 0; r < rows; ++r)
    for (std::size_t c = 0; c < columns; ++c) grid[r][c] = static_cast<char>(g[r * columns + c]);
  return grid;
}

graphics::RPlot plot_distance_field(const EuclideanDistanceField& field, bool annotate, std::size_t max_cells) {
  const auto rows = graphics::detail::rows(field.distance);
  auto plot = graphics::RPlot::create();
  {
    graphics::detail::Builder b(plot);
    const auto format = std::locale() == std::locale::classic() ? nullptr : localized_label;
    base::check(datamunge_geometry_plot_distance_field_with_formatter(
        b.c(), rows.data(), rows.size(), annotate, max_cells, format, nullptr));
  }
  return plot;
}
} // namespace datamunge::geometry
