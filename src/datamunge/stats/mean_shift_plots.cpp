/// @file mean_shift_plots.cpp
/// @brief Gaussian mean-shift paths, basins and density surface (wrapper over mean_shift_plots.h).

#include <datamunge/stats/mean_shift_plots.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/mean_shift_plots.h>

#include "../plot/detail/builder.hpp"

namespace datamunge::stats {

namespace {
datamunge_cmat_f64 view(const linalg::DenseMatrix<double>& m) noexcept {
  return datamunge_cmat_f64_of(m.data().data(), m.rows(), m.cols());
}
} // namespace

std::vector<std::vector<double>> mean_shift_path(const linalg::DenseMatrix<double>& X, const std::vector<double>& start, double h,
                                                 std::size_t max_iterations, double tolerance) {
  double* points = nullptr;
  std::size_t n = 0;
  base::check(datamunge_stats_mean_shift_path(view(X), start.data(), start.size(), h, max_iterations, tolerance, &points, &n));
  base::CBuffer<double> owned(points);
  const std::size_t d = X.cols();
  std::vector<std::vector<double>> path;
  path.reserve(n);
  for (std::size_t q = 0; q < n; ++q) path.emplace_back(points + q * d, points + (q + 1) * d);
  return path;
}

graphics::RPlot plot_mean_shift(const linalg::DenseMatrix<double>& X, double h, const MeanShiftPlotOptions& o) {
  datamunge_stats_MeanShiftPlotOptions c = datamunge_stats_MeanShiftPlotOptions_default();
  c.resolution = o.resolution;
  c.contour_levels = o.contour_levels;
  c.max_iterations = o.max_iterations;
  c.x_label = base::text(o.x_label);
  c.y_label = base::text(o.y_label);
  auto plot = graphics::RPlot::create();
  graphics::detail::Builder b(plot);
  base::check(datamunge_stats_plot_mean_shift(b.c(), view(X), h, &c));
  return plot;
}

} // namespace datamunge::stats
