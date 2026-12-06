/// @file density_layers.cpp
/// @brief C++ value and scene adapters for native density layers.

#include <datamunge/plot/density_layers.hpp>
#include <datamunge/plot/density_layers.h>

#include "detail/builder.hpp"

#include <algorithm>
#include <limits>

namespace datamunge::graphics {

/// @brief Borrowed views and value copies for native density results.
namespace {

/// @brief Borrows a vector of coordinates or evaluation points.
/// @param values Vector owning the points.
/// @return Read-only view valid for the vector storage's lifetime.
datamunge_cvec_f64 view(const std::vector<double>& values) {
  return datamunge_cvec_f64_of(values.data(), values.size());
}

/// @brief Borrows the palette from a C++ scale.
/// @param scale Scale that owns the palette.
/// @return Native scale with equivalent limits, colors and position mapping.
datamunge_plot_ColorScale view(const ColorScale& scale) {
  return {detail::c(scale.palette), scale.palette.size(), scale.low, scale.high, scale.center, detail::c(scale.missing)};
}

/// @brief Copies the native bin record into the C++ value type.
/// @param bins Successful native result.
/// @return An independent copy of the cells and lattice geometry.
HexbinResult copy(const datamunge_plot_HexbinResult& bins) {
  HexbinResult out;
  out.cells.reserve(bins.count);
  for (std::size_t i = 0; i < bins.count; ++i)
    out.cells.push_back({bins.cells[i].x, bins.cells[i].y, bins.cells[i].count});
  out.width = bins.width;
  out.height = bins.height;
  std::copy_n(bins.box, 4, out.box.begin());
  return out;
}

/// @brief Copies a native density into separately owned C++ arrays.
/// @param grid Successful native product-kernel estimate.
/// @return Independent densities, coordinates and bandwidths.
Density2D copy(const datamunge_plot_Density2D& grid) {
  Density2D out;
  out.x.assign(grid.x, grid.x + grid.n);
  out.y.assign(grid.y, grid.y + grid.n);
  out.at_points.assign(grid.at_points, grid.at_points + grid.point_count);
  out.z.reserve(grid.n);
  for (std::size_t i = 0; i < grid.n; ++i)
    out.z.emplace_back(grid.z + i * grid.n, grid.z + (i + 1) * grid.n);
  out.bandwidth_x = grid.bandwidth_x;
  out.bandwidth_y = grid.bandwidth_y;
  return out;
}

} // namespace

double silverman_bandwidth(const std::vector<double>& sample) {
  double out{};
  base::check(datamunge_plot_silverman_bandwidth(view(sample), &out));
  return out;
}

std::vector<double> kernel_density(const std::vector<double>& sample, const std::vector<double>& grid, double bandwidth) {
  std::vector<double> out(grid.size());
  base::check(datamunge_plot_kernel_density(view(sample), view(grid), bandwidth, out.data()));
  return out;
}

HexbinResult hexbin(const std::vector<double>& x, const std::vector<double>& y, std::size_t gridsize) {
  datamunge_plot_HexbinResult result{};
  base::Handle<datamunge_plot_HexbinResult, datamunge_plot_HexbinResult_clear> owned(&result);
  base::check(datamunge_plot_hexbin(view(x), view(y), gridsize, &result));
  return copy(result);
}

HexbinResult add_hexbin(RPlot& plot, const std::vector<double>& x, const std::vector<double>& y,
                        const HexbinOptions& options) {
  detail::Builder builder(plot);
  const datamunge_plot_ColorScale scale = options.scale ? view(*options.scale) : datamunge_plot_ColorScale{};
  datamunge_plot_HexbinResult result{};
  base::Handle<datamunge_plot_HexbinResult, datamunge_plot_HexbinResult_clear> owned(&result);
  base::check(datamunge_plot_add_hexbin(builder.c(), view(x), view(y),
      {options.gridsize, options.log_counts, options.scale ? &scale : nullptr, options.color_bar,
       base::text(options.color_bar_label)}, &result));
  return copy(result);
}

Density2D kernel_density_2d(const std::vector<double>& x, const std::vector<double>& y, std::size_t n,
                            double bandwidth_x, double bandwidth_y) {
  datamunge_plot_Density2D result{};
  base::Handle<datamunge_plot_Density2D, datamunge_plot_Density2D_clear> owned(&result);
  base::check(datamunge_plot_kernel_density_2d(view(x), view(y), n, bandwidth_x, bandwidth_y, &result));
  return copy(result);
}

std::vector<double> density_levels(const Density2D& density, const std::vector<double>& coverage) {
  std::vector<double> result(coverage.size());
  base::check(datamunge_plot_density_levels(view(density.at_points), view(coverage), result.data()));
  return result;
}

Density2D add_density_contours(RPlot& plot, const std::vector<double>& x, const std::vector<double>& y,
                               const std::vector<double>& coverage, RGBA color, double stroke_width) {
  detail::Builder builder(plot);
  datamunge_plot_Density2D result{};
  base::Handle<datamunge_plot_Density2D, datamunge_plot_Density2D_clear> owned(&result);
  base::check(datamunge_plot_add_density_contours(builder.c(), view(x), view(y), view(coverage),
      detail::c(color), stroke_width, &result));
  return copy(result);
}

double ellipse_radius(double level) {
  double out{};
  base::check(datamunge_plot_ellipse_radius(level, &out));
  return out;
}

std::array<std::vector<double>, 2> ellipse_points(std::array<double, 2> center, std::array<double, 3> covariance,
                                                 double radius, std::size_t segments) {
  if (segments == std::numeric_limits<std::size_t>::max())
    base::throw_status(DATAMUNGE_LENGTH_ERROR, "density layers: workspace exceeds storage capacity");
  const auto count = std::max<std::size_t>(segments, 8) + 1;
  std::array<std::vector<double>, 2> result{std::vector<double>(count), std::vector<double>(count)};
  base::check(datamunge_plot_ellipse_points(center.data(), covariance.data(), radius, segments,
      result[0].data(), result[1].data()));
  return result;
}

std::array<std::vector<double>, 2> add_ellipse(RPlot& plot, const std::vector<double>& x, const std::vector<double>& y,
                                               double level, EllipseKind kind, RGBA color, double fill_alpha) {
  detail::Builder builder(plot);
  std::array<std::vector<double>, 2> result{std::vector<double>(73), std::vector<double>(73)};
  base::check(datamunge_plot_add_ellipse(builder.c(), view(x), view(y), level,
      kind == EllipseKind::mean ? DATAMUNGE_PLOT_ELLIPSE_MEAN : DATAMUNGE_PLOT_ELLIPSE_DATA,
      detail::c(color), fill_alpha, result[0].data(), result[1].data()));
  return result;
}

RPlot& add_ridgeline(RPlot& plot, const std::vector<std::vector<double>>& groups,
                     const std::vector<std::string>& labels, const RidgelineOptions& options) {
  detail::Builder builder(plot);
  const auto samples = detail::rows(groups);
  const detail::TextArray names(labels);
  base::check(datamunge_plot_add_ridgeline(builder.c(), samples.data(), samples.size(), names.data(), names.size(),
      {options.overlap, options.bandwidth, options.points, detail::c(options.palette), options.palette.size(),
       options.fill_alpha, options.common_scale}));
  return plot;
}

RPlot marginal_plot(const std::vector<double>& x, const std::vector<double>& y, const MarginalOptions& options) {
  auto plot = RPlot::create();
  detail::Builder builder(plot);
  base::check(datamunge_plot_marginal_plot(builder.c(), view(x), view(y),
      {options.density, options.bins, options.margin_share, detail::c(options.point_color), detail::c(options.margin_color)}));
  return plot;
}

} // namespace datamunge::graphics
