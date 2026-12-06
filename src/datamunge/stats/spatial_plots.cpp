/// @file spatial_plots.cpp
/// @brief Variograms, kriging maps, Moran and LISA plots, point-pattern envelopes, intensity
/// maps, weights graphs and residual maps (wrapper over spatial_plots.h).

#include <datamunge/stats/spatial_plots.hpp>

#include <datamunge/base/bridge.hpp>
#include <datamunge/stats/spatial_plots.h>

#include "../plot/detail/builder.hpp"

#include <memory>

namespace datamunge::stats {

using graphics::RLayout;
using graphics::RPlot;

/// @brief Converts model inputs and assembles the spatial plot panels.
namespace {

/// @brief Creates a borrowed row-major view.
datamunge_cmat_f64 cmat(const linalg::DenseMatrix<double>& m) {
  return datamunge_cmat_f64_of(m.data().data(), m.rows(), m.cols());
}

/// @brief Converts local Moran inference options to their native representation.
datamunge_stats_LocalStatisticOptions to_c(const LocalStatisticOptions& o) {
  return {o.conditional, static_cast<datamunge_stats_SpatialAlternative>(o.alternative), o.permutations, o.seed};
}

/// @brief Several plots and their builders.
struct Panels {
  std::vector<RPlot> plots; ///< Panel plots in layout order.
  std::vector<std::unique_ptr<graphics::detail::Builder>> builders; ///< Active native builders.

  /// @brief Opens a builder for each of n empty plots.
  /// @param n Number of panels.
  explicit Panels(std::size_t n) {
    plots.reserve(n);
    for (std::size_t i = 0; i < n; ++i) plots.push_back(RPlot::create());
    for (auto& p : plots) builders.push_back(std::make_unique<graphics::detail::Builder>(p));
  }
  /// @brief Returns the borrowed builder for panel i.
  datamunge_plot_PlotBuilder* operator[](std::size_t i) { return builders[i]->c(); }
  /// @brief Ends the builders and lays the plots out.
  RLayout layout(std::size_t rows, std::size_t cols, std::size_t w, std::size_t h) {
    builders.clear();
    auto l = RLayout::create(rows, cols);
    for (auto& p : plots) l.add(p);
    l.size(w, h).fit_panels();
    return l;
  }
};

}  // namespace

RPlot plot_variogram(const std::vector<VariogramBin>& bins, const std::vector<VariogramModel>& models, bool show_pairs) {
  std::vector<datamunge_stats_VariogramBin> cb;
  cb.reserve(bins.size());
  for (const auto& b : bins) cb.push_back({b.distance, b.gamma, b.pairs, b.direction, b.lower, b.upper});
  std::vector<datamunge_stats_VariogramModel> cm;
  cm.reserve(models.size());
  for (const auto& m : models) cm.push_back({static_cast<int>(m.kind), m.nugget, m.partial_sill, m.range, m.kappa});
  auto p = RPlot::create();
  {
    graphics::detail::Builder b(p);
    base::check(datamunge_stats_plot_variogram(b.c(), cb.data(), cb.size(), cm.data(), cm.size(), show_pairs));
  }
  return p;
}

RLayout plot_kriging(const linalg::DenseMatrix<double>& coordinates, const std::vector<double>& values,
                     const std::vector<double>& x, const std::vector<double>& y, const KrigingResult& result) {
  Panels p(2);
  base::check(datamunge_stats_plot_kriging(p[0], p[1], cmat(coordinates), values.data(), values.size(), x.data(), x.size(),
                                           y.data(), y.size(), result.prediction.data(), result.prediction.size(),
                                           result.variance.data(), result.variance.size()));
  return p.layout(1, 2, 1300, 560);
}

RPlot plot_moran_scatter(const std::vector<double>& values, const linalg::DenseMatrix<double>& weights,
                         const std::string& title) {
  auto p = RPlot::create();
  {
    graphics::detail::Builder b(p);
    base::check(datamunge_stats_plot_moran_scatter(b.c(), values.data(), values.size(), cmat(weights), base::text(title)));
  }
  return p;
}

RLayout plot_lisa(const linalg::DenseMatrix<double>& coordinates, const std::vector<double>& values,
                  const linalg::DenseMatrix<double>& weights, const LocalStatisticOptions& options, double alpha,
                  double cell_size) {
  const auto o = to_c(options);
  Panels p(2);
  base::check(datamunge_stats_plot_lisa(p[0], p[1], cmat(coordinates), values.data(), values.size(), cmat(weights), &o, alpha,
                                        cell_size));
  return p.layout(1, 2, 1300, 560);
}

RLayout plot_point_pattern_functions(const linalg::DenseMatrix<double>& points, const RectangleWindow& window,
                                     const std::vector<double>& r, std::size_t simulations, std::uint64_t seed) {
  const datamunge_stats_RectangleWindow w{window.xmin, window.xmax, window.ymin, window.ymax};
  Panels p(4);
  base::check(datamunge_stats_plot_point_pattern_functions(p[0], p[1], p[2], p[3], cmat(points), &w, r.data(), r.size(),
                                                           simulations, seed));
  return p.layout(2, 2, 1200, 900);
}

RPlot plot_intensity(const linalg::DenseMatrix<double>& points, const RectangleWindow& window,
                     const KernelIntensityOptions& options, std::size_t grid) {
  const datamunge_stats_RectangleWindow w{window.xmin, window.xmax, window.ymin, window.ymax};
  const datamunge_stats_KernelIntensityOptions o{options.bandwidth, options.edge_correction ? 1 : 0};
  auto p = RPlot::create();
  {
    graphics::detail::Builder b(p);
    base::check(datamunge_stats_plot_intensity(b.c(), cmat(points), &w, &o, grid));
  }
  return p;
}

RPlot plot_weights_graph(const linalg::DenseMatrix<double>& coordinates, const linalg::DenseMatrix<double>& weights,
                         const std::string& title) {
  auto p = RPlot::create();
  {
    graphics::detail::Builder b(p);
    base::check(datamunge_stats_plot_weights_graph(b.c(), cmat(coordinates), cmat(weights), base::text(title)));
  }
  return p;
}

RPlot plot_spatial_values(const linalg::DenseMatrix<double>& coordinates, const std::vector<double>& values,
                          const std::string& title, double cell_size, bool diverging) {
  auto p = RPlot::create();
  {
    graphics::detail::Builder b(p);
    base::check(datamunge_stats_plot_spatial_values(b.c(), cmat(coordinates), values.data(), values.size(), base::text(title),
                                                    cell_size, diverging));
  }
  return p;
}

RLayout plot_spatial_residuals(const linalg::DenseMatrix<double>& coordinates, const std::vector<double>& residuals,
                               const linalg::DenseMatrix<double>& weights, double cell_size, const std::string& title) {
  Panels p(2);
  base::check(datamunge_stats_plot_spatial_residuals(p[0], p[1], cmat(coordinates), residuals.data(), residuals.size(),
                                                     cmat(weights), cell_size, base::text(title)));
  return p.layout(1, 2, 1300, 560);
}

}  // namespace datamunge::stats
