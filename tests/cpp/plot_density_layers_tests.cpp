/// @file plot_density_layers_tests.cpp
/// @brief Checks hexbin counts, 2-D density levels, ellipses, ridgelines and marginal plots
///        against the data they summarize.

#include <datamunge/plot/density_layers.hpp>

#include <gtest/gtest.h>

#include <cmath>
#include <numbers>
#include <random>

namespace g = datamunge::graphics;
using Kind = g::DataSeries::Kind;

namespace {
/// @brief n bivariate normal points with correlation rho.
std::pair<std::vector<double>, std::vector<double>> normal_cloud(std::size_t n, double rho, unsigned seed) {
  std::mt19937 gen(seed);
  std::normal_distribution<double> z;
  std::vector<double> x(n), y(n);
  for (std::size_t i = 0; i < n; ++i) {
    x[i] = z(gen);
    y[i] = rho * x[i] + std::sqrt(1 - rho * rho) * z(gen);
  }
  return {x, y};
}
} // namespace

TEST(PlotDensityLayers, HexbinAssignsEveryPointToItsNearestCentre) {
  const auto [x, y] = normal_cloud(2000, 0.5, 1);
  const auto h = g::hexbin(x, y, 12);
  std::size_t total = 0;
  for (const auto& c : h.cells) total += c.count;
  EXPECT_EQ(total, x.size());
  // Recount by brute force: nearest centre under (du)^2 + 3 (dv)^2 among the nonempty centres.
  // Points equidistant from two centres may go to either, so each count must lie between the
  // number of points uniquely nearest the cell and the number with the cell among their nearest.
  std::vector<std::size_t> unique(h.cells.size()), any(h.cells.size());
  for (std::size_t k = 0; k < x.size(); ++k) {
    std::vector<double> d(h.cells.size());
    for (std::size_t c = 0; c < h.cells.size(); ++c) {
      const double du = (x[k] - h.cells[c].x) / h.width, dv = (y[k] - h.cells[c].y) / h.height;
      d[c] = du * du + 3 * dv * dv;
    }
    const double best = *std::min_element(d.begin(), d.end());
    std::size_t ties = 0, last = 0;
    for (std::size_t c = 0; c < d.size(); ++c)
      if (d[c] <= best + 1e-9) ++any[c], ++ties, last = c;
    if (ties == 1) ++unique[last];
  }
  for (std::size_t c = 0; c < h.cells.size(); ++c) {
    EXPECT_GE(h.cells[c].count, unique[c]);
    EXPECT_LE(h.cells[c].count, any[c]);
  }
  auto plt = g::RPlot::create();
  g::add_hexbin(plt, x, y, {.gridsize = 12, .scale = {}, .color_bar = false});
  EXPECT_EQ(plt.series().size(), h.cells.size());
  EXPECT_THROW(g::hexbin({1.0}, {}, 5), std::invalid_argument);
}

TEST(PlotDensityLayers, KernelDensityIntegratesToOne) {
  std::vector<double> s{-1, 0, 0.5, 2, 3};
  std::vector<double> grid;
  for (int k = 0; k <= 2000; ++k) grid.push_back(-10 + 20.0 * k / 2000);
  const auto d = g::kernel_density(s, grid);
  double area = 0;
  for (std::size_t k = 1; k < grid.size(); ++k) area += 0.5 * (d[k] + d[k - 1]) * (grid[k] - grid[k - 1]);
  EXPECT_NEAR(area, 1.0, 1e-6);
  EXPECT_NEAR(g::silverman_bandwidth({1, 2, 3, 4, 5}), 0.9 * std::min(std::sqrt(2.5), 2.0 / 1.34) * std::pow(5.0, -0.2), 1e-12);
}

TEST(PlotDensityLayers, DensityLevelsCoverTheirShareOfPoints) {
  const auto [x, y] = normal_cloud(800, 0.0, 2);
  const auto d = g::kernel_density_2d(x, y, 40);
  const auto lv = g::density_levels(d, {0.5, 0.9});
  for (int k = 0; k < 2; ++k) {
    const double share = std::count_if(d.at_points.begin(), d.at_points.end(), [&](double v) { return v >= lv[k]; }) /
                         static_cast<double>(x.size());
    EXPECT_NEAR(share, k == 0 ? 0.5 : 0.9, 0.01);
  }
  EXPECT_GT(lv[0], lv[1]);
  // The grid density integrates to about one.
  double sum = 0;
  for (const auto& r : d.z)
    for (double v : r) sum += v;
  EXPECT_NEAR(sum * (d.x[1] - d.x[0]) * (d.y[1] - d.y[0]), 1.0, 0.02);
  EXPECT_THROW(g::density_levels(d, {1.0}), std::invalid_argument);
}

TEST(PlotDensityLayers, EllipsesHaveTheStatedMahalanobisRadius) {
  EXPECT_NEAR(g::ellipse_radius(0.95), std::sqrt(5.991464547107979), 1e-9);
  const std::array<double, 3> cov{2.0, 0.6, 1.0};
  const auto e = g::ellipse_points({1, -1}, cov, 2.0, 36);
  const double det = cov[0] * cov[2] - cov[1] * cov[1];
  for (std::size_t k = 0; k < e[0].size(); ++k) {
    const double dx = e[0][k] - 1, dy = e[1][k] + 1;
    const double m = (cov[2] * dx * dx - 2 * cov[1] * dx * dy + cov[0] * dy * dy) / det;
    EXPECT_NEAR(m, 4.0, 1e-9);
  }
  EXPECT_THROW(g::ellipse_points({0, 0}, {1, 2, 1}, 1), std::invalid_argument);
  // The 95% data ellipse of a large normal sample holds about 95% of it.
  const auto [x, y] = normal_cloud(4000, 0.7, 3);
  auto plt = g::RPlot::create();
  g::add_ellipse(plt, x, y, 0.95);
  double mx = 0, my = 0;
  for (std::size_t i = 0; i < x.size(); ++i) mx += x[i] / x.size(), my += y[i] / y.size();
  double sxx = 0, sxy = 0, syy = 0;
  for (std::size_t i = 0; i < x.size(); ++i)
    sxx += (x[i] - mx) * (x[i] - mx), sxy += (x[i] - mx) * (y[i] - my), syy += (y[i] - my) * (y[i] - my);
  sxx /= x.size() - 1, sxy /= x.size() - 1, syy /= x.size() - 1;
  const double dt = sxx * syy - sxy * sxy;
  std::size_t inside = 0;
  for (std::size_t i = 0; i < x.size(); ++i) {
    const double dx = x[i] - mx, dy = y[i] - my;
    inside += (syy * dx * dx - 2 * sxy * dx * dy + sxx * dy * dy) / dt <= std::pow(g::ellipse_radius(0.95), 2);
  }
  EXPECT_NEAR(inside / 4000.0, 0.95, 0.012);
  const auto mean_e = g::add_ellipse(plt, x, y, 0.95, g::EllipseKind::mean);
  double width = *std::max_element(mean_e[0].begin(), mean_e[0].end()) - *std::min_element(mean_e[0].begin(), mean_e[0].end());
  EXPECT_NEAR(width, 2 * g::ellipse_radius(0.95) * std::sqrt(sxx / 4000), 1e-3);
}

TEST(PlotDensityLayers, RidgelinesStackDensitiesOnIntegerBaselines) {
  auto plt = g::RPlot::create();
  g::add_ridgeline(plt, {{0, 1, 2, 1.5}, {5, 6, 7, 6.5}, {2, 3, 4}}, {"a", "b", "c"},
                   {.overlap = 1.0, .palette = {}});
  const auto& s = plt.series();
  ASSERT_EQ(s.size(), 6u);
  // Drawn top group first: polygon of group 2 has baseline y = 2 and peaks at most 3.
  EXPECT_DOUBLE_EQ(s[0].y.front(), 2.0);
  double peak = 0;
  for (const auto& layer : s)
    if (layer.kind == Kind::Line) peak = std::max(peak, *std::max_element(layer.y.begin(), layer.y.end()) - std::floor(layer.y.front() + 1e-9));
  EXPECT_NEAR(peak, 1.0, 1e-9);  // tallest ridge reaches exactly `overlap`
  EXPECT_THROW(g::add_ridgeline(plt, {{1.0}}), std::invalid_argument);
}

TEST(PlotDensityLayers, MarginalHistogramsCountTheData) {
  const std::vector<double> x{0, 0.1, 0.2, 5, 10}, y{1, 1, 1, 2, 3};
  const auto plt = g::marginal_plot(x, y, {.bins = 4});
  // Bars above the scatter: tallest x bin (first) has normalized height 1.
  std::size_t bars = 0;
  for (const auto& s : plt.series())
    if (s.kind == Kind::Polygon) ++bars;
  EXPECT_EQ(bars, 3u + 3u);  // x bins: 3 nonempty; y bins: 3 nonempty
  EXPECT_GT(plt.y_max(), 3.0);
  EXPECT_GT(plt.x_max(), 10.0);
  EXPECT_EQ(plt.series().back().kind, Kind::Scatter);
}
