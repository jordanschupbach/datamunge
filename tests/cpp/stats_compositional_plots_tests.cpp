/// @file stats_compositional_plots_tests.cpp
/// @brief Checks compositional figures against direct log-ratio computations.

#include <datamunge/stats/compositional.hpp>
#include <datamunge/stats/compositional_plots.hpp>
#include <datamunge/stats/glm_plots.hpp>

#include <gtest/gtest.h>

#include <cmath>
#include <random>

namespace s = datamunge::stats;
using Kind = datamunge::graphics::DataSeries::Kind;
using datamunge::linalg::DenseMatrix;

namespace {

/// Logistic-normal compositions with @p parts parts and two groups of 25 rows.
DenseMatrix<double> compositions(std::size_t parts, std::vector<std::string>& groups) {
  std::mt19937_64 rng(5);
  std::normal_distribution<double> z;
  DenseMatrix<double> x(50, parts);
  groups.clear();
  for (std::size_t i = 0; i < 50; ++i) {
    const bool second = i >= 25;
    const double common = z(rng);
    for (std::size_t j = 0; j < parts; ++j)
      x(i, j) = std::exp(0.4 * z(rng) + (j == 0 ? 0.6 * common : 0.0) + (second && j == 1 ? 0.8 : 0.0));
    groups.push_back(second ? "B" : "A");
  }
  return x;
}

} // namespace

TEST(CompositionalPlots, TernaryCentreIsTheClosedGeometricMean) {
  std::vector<std::string> groups;
  const auto x = compositions(3, groups);
  const auto plot = s::plot_ternary(x, {"a", "b", "c"});
  const auto centre = s::compositional_center(x);
  const auto expected = s::ternary_xy(centre[0], centre[1], centre[2]);
  const datamunge::graphics::DataSeries* marker = nullptr;
  for (const auto& sr : plot.series())
    if (sr.kind == Kind::Scatter && sr.x.size() == 1) marker = &sr;
  ASSERT_NE(marker, nullptr);
  EXPECT_NEAR(marker->x[0], expected[0], 1e-10);
  EXPECT_NEAR(marker->y[0], expected[1], 1e-10);
  EXPECT_THROW((void)s::plot_ternary(x, {"a", "b", "c"}, {}, 1.0), std::invalid_argument);
}

TEST(CompositionalPlots, ClrBiplotLinksMatchLogRatioSpread) {
  std::vector<std::string> groups;
  const auto x = compositions(3, groups);
  const auto plot = s::plot_clr_biplot(x, {"a", "b", "c"}, groups);
  const datamunge::graphics::DataSeries* arrows = nullptr;
  for (const auto& sr : plot.series())
    if (sr.kind == Kind::Segment) arrows = &sr;
  ASSERT_NE(arrows, nullptr);
  // Each arrow is three segments (shaft, two head strokes); the shaft's end is the ray tip.
  const auto tip = [&](std::size_t j) { return std::pair{arrows->x[6 * j + 1], arrows->y[6 * j + 1]}; };
  const auto tau = s::variation_matrix(x);
  const auto link2 = [&](std::size_t i, std::size_t j) {
    const auto [xi, yi] = tip(i);
    const auto [xj, yj] = tip(j);
    return (xi - xj) * (xi - xj) + (yi - yj) * (yi - yj);
  };
  // With three parts the biplot is exact: link² is the same multiple of var(log x_i/x_j).
  const double ratio = link2(0, 1) / tau(0, 1);
  EXPECT_NEAR(link2(0, 2) / tau(0, 2), ratio, 1e-8 * ratio);
  EXPECT_NEAR(link2(1, 2) / tau(1, 2), ratio, 1e-8 * ratio);
}

TEST(CompositionalPlots, DendrogramBarsAreBalanceVariances) {
  std::vector<std::string> groups;
  const auto x = compositions(4, groups);
  const DenseMatrix<double> sbp(4, 3, {1, 1, 0, -1, 0, 1, -1, 0, -1, 1, -1, 0});
  const auto plot = s::plot_balance_dendrogram(x, sbp, {"a", "b", "c", "d"}, groups);
  const auto b = s::ilr(x, s::balance_basis(sbp));
  std::vector<const datamunge::graphics::DataSeries*> segs;
  for (const auto& sr : plot.series())
    if (sr.kind == Kind::Segment) segs.push_back(&sr);
  ASSERT_EQ(segs.size(), 18u);  // six segment layers per balance
  for (std::size_t k = 0; k < 3; ++k) {
    double mean = 0, var = 0;
    for (std::size_t i = 0; i < x.rows(); ++i) mean += b(i, k) / x.rows();
    for (std::size_t i = 0; i < x.rows(); ++i) var += (b(i, k) - mean) * (b(i, k) - mean) / (x.rows() - 1);
    const auto& bar = *segs[6 * k + 5];
    EXPECT_NEAR(bar.y[1] - bar.y[0], var, 1e-10);
  }
  const DenseMatrix<double> not_sbp(4, 3, {1, 1, 1, -1, 1, 1, -1, -1, 1, 1, -1, -1});
  EXPECT_THROW((void)s::plot_balance_dendrogram(x, not_sbp, {"a", "b", "c", "d"}), std::invalid_argument);
}
