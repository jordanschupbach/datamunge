/// @file stats_regularization_plots_tests.cpp
/// @brief Checks regularization, covariance and PLS figures against the fits and direct computations.

#include <datamunge/stats/regularization_plots.hpp>

#include <datamunge/linalg/eigen.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>

namespace s = datamunge::stats;
using Kind = datamunge::graphics::DataSeries::Kind;
using datamunge::linalg::DenseMatrix;

namespace {

struct Data {
  DenseMatrix<double> x;
  std::vector<double> y;
};

Data regression(std::size_t n, std::uint64_t seed) {
  std::mt19937_64 rng(seed);
  std::normal_distribution<double> z;
  Data d{DenseMatrix<double>(n, 4), std::vector<double>(n)};
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < 4; ++j) d.x(i, j) = z(rng);
    d.y[i] = 1 + 2 * d.x(i, 0) - 1 * d.x(i, 1) + 0.5 * z(rng);
  }
  return d;
}

std::size_t count_kind(const datamunge::graphics::RPlot& p, Kind k) {
  return static_cast<std::size_t>(std::ranges::count_if(p.series(), [&](const auto& s) { return s.kind == k; }));
}

} // namespace

TEST(RegularizationPlots, PathSummariesMatchLeastSquares) {
  const auto d = regression(60, 1);
  // Path: all-zero fit, then exact least squares (normal equations with an intercept).
  // SIMPLS with as many components as predictors is ordinary least squares.
  DenseMatrix<double> ym(60, 1);
  for (std::size_t i = 0; i < 60; ++i) ym(i, 0) = d.y[i];
  const auto pls = s::fit_simpls(d.x, ym, 4);
  const auto coef = pls.coefficients();
  std::vector<double> beta{pls.response_means[0]};
  for (std::size_t j = 0; j < 4; ++j) beta.push_back(coef(j, 0)), beta[0] -= coef(j, 0) * pls.predictor_means[j];
  DenseMatrix<double> b(2, 4, 0.0);
  for (std::size_t j = 0; j < 4; ++j) b(1, j) = beta[j + 1];
  const auto path = s::coefficient_path({"a", "b", "c", "d"}, {1, 0.01}, b, d.x, d.y);
  EXPECT_NEAR(path.deviance_explained[0], 0.0, 1e-12);
  double ybar = std::accumulate(d.y.begin(), d.y.end(), 0.0) / 60, tss = 0, rss = 0;
  for (std::size_t i = 0; i < 60; ++i) {
    double f = beta[0];
    for (std::size_t j = 0; j < 4; ++j) f += beta[j + 1] * d.x(i, j);
    rss += (d.y[i] - f) * (d.y[i] - f), tss += (d.y[i] - ybar) * (d.y[i] - ybar);
  }
  EXPECT_NEAR(path.deviance_explained[1], 1 - rss / tss, 1e-10);
  EXPECT_EQ(path.nonzero[0], 0u);
  EXPECT_EQ(path.nonzero[1], 4u);
  EXPECT_NEAR(path.l1_norm[1], std::abs(beta[1]) + std::abs(beta[2]) + std::abs(beta[3]) + std::abs(beta[4]), 1e-12);
  const auto plot = s::plot_coefficient_path(path, s::PathAxis::deviance_explained);
  // One line per coefficient after the zero line; its x is the explained fraction.
  const auto& line = plot.series()[1];
  ASSERT_EQ(line.kind, Kind::Line);
  EXPECT_NEAR(line.x[1], path.deviance_explained[1], 1e-12);
  EXPECT_NEAR(line.y[1], beta[1], 1e-12);
}

TEST(RegularizationPlots, GroupLassoPathMarksGroupEntries) {
  const auto d = regression(80, 2);
  const std::vector<std::size_t> groups{7, 7, 3, 3};
  const auto fits = s::group_lasso_path(d.x, d.y, groups, {.path_length = 15});
  const auto path = s::coefficient_path(fits, d.x, d.y, groups, {}, {"second", "first"});
  EXPECT_EQ(path.groups, (std::vector<std::size_t>{1, 1, 0, 0}));
  for (std::size_t r = 0; r < fits.size(); ++r) {
    EXPECT_DOUBLE_EQ(path.coefficients(r, 0), fits[r].coefficients[0]);
    EXPECT_EQ(path.nonzero[r], static_cast<std::size_t>(std::ranges::count_if(fits[r].coefficients, [](double v) { return v != 0; })));
  }
  // The strong group {7} enters first; its entry is the first fit with an active group.
  const auto plot = s::plot_coefficient_path(path);
  std::vector<double> entries;
  for (const auto& sr : plot.series())
    if (sr.kind == Kind::Line && sr.x.size() == 2 && sr.x[0] == sr.x[1]) entries.push_back(sr.x[0]);
  ASSERT_EQ(entries.size(), 2u);
  std::size_t first = 0;
  while (fits[first].active_groups.empty()) ++first;
  EXPECT_NEAR(std::max(entries[0], entries[1]), std::log(fits[first].lambda), 1e-12);
}

TEST(RegularizationPlots, FusedLassoStepsFollowSegments) {
  const std::vector<double> signal{0, 0.1, -0.1, 2, 2.1, 1.9, 2, -1, -1.1};
  DenseMatrix<double> x(9, 9, 0.0);
  for (std::size_t j = 0; j < 9; ++j) x(j, j) = 1;
  const auto fit = s::fused_lasso(x, signal, {.lambda_difference = 0.02});
  const auto plot = s::plot_fused_lasso(fit, signal);
  const auto& steps = *std::ranges::find_if(plot.series(), [](const auto& sr) { return sr.label == "Fused fit"; });
  ASSERT_EQ(steps.y.size(), 2 * fit.segments.size());
  for (std::size_t k = 0; k < fit.segments.size(); ++k) EXPECT_DOUBLE_EQ(steps.y[2 * k], fit.segments[k].level);
  EXPECT_EQ(plot.subtitle_text(), std::format("{} segments, {} jumps", fit.segments.size(), fit.segments.size() - 1));
  EXPECT_EQ(fit.segments.size(), 3u);
}

TEST(RegularizationPlots, PartialCorrelationsMatchGraphicalLassoEdges) {
  const DenseMatrix<double> cov(4, 4, std::vector<double>{1, .6, .3, .1, .6, 1, .5, .2, .3, .5, 1, .4, .1, .2, .4, 1});
  const auto fit = s::graphical_lasso(cov, 0.12);
  const auto r = s::partial_correlations(fit.precision);
  for (const auto& e : fit.edges) EXPECT_NEAR(r(e.first, e.second), e.partial_correlation, 1e-12);
  const auto layout = s::plot_graphical_lasso(fit, {"a", "b", "c", "d"});
  EXPECT_EQ(layout.panel_count(), 2u);
  EXPECT_EQ(layout.panel(0).subtitle_text().substr(0, std::to_string(fit.edges.size()).size() + 6),
            std::format("{} edges", fit.edges.size()));
  const std::vector<double> rho{0.05, 0.2, 0.35, 0.7};
  const auto path = s::graphical_lasso_path(cov, rho);
  for (std::size_t k = 1; k < path.size(); ++k) EXPECT_LE(path[k].edges.size(), path[k - 1].edges.size());
  EXPECT_EQ(path.back().edges.size(), 0u);
  const auto drawn = s::plot_graphical_lasso_path(rho, path, {"a", "b", "c", "d"});
  EXPECT_EQ(drawn.panel_count(), 5u);
  const auto& counts = drawn.panel(4);
  // The count panel's first line holds the edge counts in penalty order.
  const auto& line = counts.series().front();
  for (std::size_t k = 0; k < rho.size(); ++k) EXPECT_EQ(line.y[k], static_cast<double>(path[k].edges.size()));
}

TEST(RegularizationPlots, KnockoffPointsSplitAtThreshold) {
  s::KnockoffFilterResult r;
  r.statistics = {3, -0.4, 1.2, 0.2, 2.5, -1.1};
  r.threshold = 1.2;
  r.selected = {0, 2, 4};
  const auto p = s::plot_knockoff_statistics(r, {}, 0.2);
  const auto& sel = *std::ranges::find_if(p.series(), [](const auto& sr) { return sr.label == "Selected"; });
  EXPECT_EQ(sel.y, (std::vector<double>{3, 1.2, 2.5}));
  for (double w : sel.y) EXPECT_GE(w, r.threshold);
  r.threshold = std::numeric_limits<double>::infinity();
  r.selected.clear();
  EXPECT_EQ(s::plot_knockoff_statistics(r, {}, 0.1).subtitle_text(), "target FDR 0.1; no threshold reached; 0 selected");
}

TEST(RegularizationPlots, ShrinkageEigenvaluesAreDrawn) {
  std::mt19937_64 rng(5);
  std::normal_distribution<double> z;
  DenseMatrix<double> x(8, 6);
  for (std::size_t i = 0; i < 8; ++i)
    for (std::size_t j = 0; j < 6; ++j) x(i, j) = z(rng);
  const auto lw = s::ledoit_wolf_covariance(x);
  const auto layout = s::plot_covariance_shrinkage({{"Ledoit-Wolf", lw.covariance}});
  const auto values = datamunge::linalg::symmetric_eigen(lw.covariance).eigenvalues;
  const auto& line = layout.panel(0).series().front();
  for (std::size_t k = 0; k < values.size(); ++k) EXPECT_NEAR(line.y[k], values[k], 1e-10);
  // Shrinkage toward a spherical target lifts the smallest eigenvalue to at least its weight times the target.
  EXPECT_GE(values.back(), lw.shrinkage * lw.target_variance - 1e-12);
}

TEST(RegularizationPlots, VipSquaresAverageOne) {
  const auto d = regression(50, 3);
  DenseMatrix<double> y(50, 1);
  for (std::size_t i = 0; i < 50; ++i) y(i, 0) = d.y[i];
  const auto fit = s::fit_simpls(d.x, y, 3);
  for (std::size_t a = 1; a <= 3; ++a) {
    const auto v = s::vip_scores(fit, a);
    double sq = 0;
    for (double x : v) sq += x * x;
    EXPECT_NEAR(sq / 4, 1.0, 1e-10);
  }
  // With one component the VIP is proportional to |w_j|, and the strongest predictor is x1.
  const auto v1 = s::vip_scores(fit, 1);
  EXPECT_EQ(std::ranges::max_element(v1) - v1.begin(), 0);
  const auto layout = s::plot_pls(fit, {"a", "b", "c", "d"}, {4, 1, 0.3, 0.31});
  EXPECT_EQ(layout.panel_count(), 4u);
  EXPECT_EQ(layout.panel(2).subtitle_text(), "lowest at 2 components");
  EXPECT_THROW((void)s::vip_scores(fit, 4), std::invalid_argument);
}
