/// @file stats_mixed_model_plots_tests.cpp
/// @brief Checks mixed-model, longitudinal, panel and repeated-measures figures against the fits
///        and direct computations.

#include <datamunge/stats/mixed_model_plots.hpp>

#include <datamunge/random/distributions.hpp>

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>

namespace s = datamunge::stats;
using Kind = datamunge::graphics::DataSeries::Kind;
using datamunge::dstruct::DataFrame;
using datamunge::linalg::DenseMatrix;

namespace {

const datamunge::graphics::DataSeries& nth(const datamunge::graphics::Plot& p, Kind k, std::size_t skip = 0) {
  for (const auto& sr : p.series())
    if (sr.kind == k && skip-- == 0) return sr;
  throw std::runtime_error("series not found");
}

/// Balanced random-intercept data: g groups of m, y = 2 + 0.5 t + b_g + e.
DataFrame intercept_data(std::size_t g, std::size_t m, std::uint64_t seed, double sb = 1.0) {
  std::mt19937_64 rng(seed);
  std::normal_distribution<double> z;
  std::vector<double> y, t;
  std::vector<std::string> grp;
  for (std::size_t i = 0; i < g; ++i) {
    const double b = sb * z(rng);
    for (std::size_t j = 0; j < m; ++j) {
      t.push_back(static_cast<double>(j));
      y.push_back(2 + 0.5 * static_cast<double>(j) + b + 0.7 * z(rng));
      grp.push_back(std::format("g{:02}", i));
    }
  }
  DataFrame d;
  d.add_column("y", y);
  d.add_column("t", t);
  d.add_column("g", grp);
  return d;
}

} // namespace

TEST(MixedModelPlots, BalancedInterceptConditionalVarianceIsClosedForm) {
  // Balanced random intercept: Var(b_g | y) = sigma^2 tau^2 / (sigma^2 + m tau^2) and the mode
  // shrinks the group's mean marginal residual by m tau^2 / (sigma^2 + m tau^2).
  const std::size_t m = 5;
  const s::LMM fit(intercept_data(12, m, 1), "y ~ t + (1 | g)");
  const double s2 = fit.residual_variance(), t2 = fit.random_effect_covariance()(0, 0);
  const double shrink = m * t2 / (s2 + m * t2);
  const auto ls = fit.group_least_squares_effects();
  for (std::size_t g = 0; g < 12; ++g) {
    EXPECT_NEAR(fit.random_effect_conditional_variances()[g][0], s2 * t2 / (s2 + m * t2), 1e-8);
    EXPECT_NEAR(fit.random_effects()[g][0], shrink * ls[g][0], 1e-8);
  }
  const auto marginal = fit.marginal_fitted_values();
  for (std::size_t i = 0; i < marginal.size(); ++i)
    EXPECT_NEAR(marginal[i] + fit.random_effects()[fit.row_groups()[i]][0], fit.fitted_values()[i], 1e-9);
  EXPECT_NEAR(fit.residual_variance_at(fit.theta()), s2, 1e-9 * s2);
}

TEST(MixedModelPlots, CaterpillarSortsModesWithIntervals) {
  const s::LMM fit(intercept_data(10, 4, 2), "y ~ t + (1 | g)");
  const auto sets = s::random_effect_sets(fit);
  ASSERT_EQ(sets.size(), 1u);
  const auto layout = s::plot_caterpillar(sets, 0.9);
  const auto& pts = nth(layout.panel(0), Kind::Scatter);
  EXPECT_TRUE(std::ranges::is_sorted(pts.x));
  const auto& seg = nth(layout.panel(0), Kind::Segment);
  const double z = datamunge::random::normal_quantile(0.95);
  for (std::size_t r = 0; r < pts.x.size(); ++r) {
    const auto g = static_cast<std::size_t>(std::ranges::find(sets[0].modes, pts.x[r]) - sets[0].modes.begin());
    EXPECT_NEAR(seg.x[2 * r] , pts.x[r] - z * sets[0].sds[g], 1e-12);
  }
  const auto qq = s::plot_random_effects_qq(sets);
  auto sorted = sets[0].modes;
  std::ranges::sort(sorted);
  EXPECT_EQ(nth(qq.panel(0), Kind::Scatter).y, sorted);
}

TEST(MixedModelPlots, SpaghettiShrinkageAndResidualsUseTheFit) {
  const s::LMM fit(intercept_data(8, 5, 3), "y ~ t + (1 | g)");
  std::vector<double> t;
  for (std::size_t i = 0; i < 40; ++i) t.push_back(static_cast<double>(i % 5));
  const auto sp = s::plot_spaghetti(fit, t, "t", 4);
  ASSERT_EQ(sp.panel_count(), 4u);
  const auto shrink = s::plot_shrinkage(fit);
  const auto ls = fit.group_least_squares_effects();
  const auto& unpooled = nth(shrink, Kind::Scatter);
  for (std::size_t g = 0; g < 8; ++g) EXPECT_NEAR(unpooled.x[g], ls[g][0], 1e-12);
  const auto res = s::plot_mixed_residuals(fit);
  const auto marginal = fit.marginal_fitted_values();
  const auto& mres = nth(res.panel(1), Kind::Scatter);
  for (std::size_t i = 0; i < 40; ++i) EXPECT_NEAR(mres.y[i], fit.response()[i] - marginal[i], 1e-12);
}

TEST(MixedModelPlots, ProfileIntervalMatchesDevianceCutoff) {
  const s::LMM fit(intercept_data(15, 4, 4), "y ~ t + (1 | g)");
  const auto v = s::variance_shares(fit, 0.95);
  ASSERT_EQ(v.lower.size(), 2u);
  EXPECT_LT(v.lower[0], v.shares[0]);
  EXPECT_GT(v.upper[0], v.shares[0]);
  // Map the ICC limits back to theta and check the deviance rises by the chi-square cutoff.
  const double d0 = fit.deviance_at(fit.theta()), cut = datamunge::random::chi_squared_quantile(0.95, 1);
  const double hi = std::sqrt(v.upper[0] / (1 - v.upper[0]));
  EXPECT_NEAR(fit.deviance_at({hi}) - d0, cut, 1e-6);
  EXPECT_NEAR(v.lower[1], 1 - v.upper[0], 1e-12);
  const auto plot = s::plot_variance_components(v);
  EXPECT_TRUE(plot.subtitle_text().starts_with("intraclass correlation"));
  const auto z = s::profile_lmm(fit, 15, 0);
  // zeta crosses ±1.96 at the profile limits of theta.
  const auto& x = z.values[0];
  const auto& zeta = z.zeta[0];
  for (std::size_t k = 0; k + 1 < x.size(); ++k)
    if (zeta[k] < 1.959964 && zeta[k + 1] >= 1.959964) {
      EXPECT_LE(x[k], hi);
      EXPECT_GE(x[k + 1], hi);
    }
  EXPECT_EQ(s::plot_zeta(z).panel_count(), 1u);
}

TEST(MixedModelPlots, VarianceComponentBootstrapAndCovarianceHeatmap) {
  std::mt19937_64 rng(5);
  std::normal_distribution<double> z;
  DenseMatrix<double> x(60, 1, 1.0), zg(60, 6, 0.0);
  std::vector<double> y(60);
  std::vector<double> b(6);
  for (auto& v : b) v = z(rng);
  for (std::size_t i = 0; i < 60; ++i) zg(i, i / 10) = 1, y[i] = 1 + b[i / 10] + 0.5 * z(rng);
  const auto fit = s::fit_variance_components(x, y, {zg});
  const auto v = s::variance_shares(fit, x, {zg}, {"group"}, 60, 0.9, 3);
  ASSERT_EQ(v.lower.size(), 2u);
  EXPECT_NEAR(v.shares[0], fit.variances[0] / (fit.variances[0] + fit.residual_variance), 1e-12);
  EXPECT_LT(v.lower[0], v.upper[0]);
  const DenseMatrix<double> cov(3, 3, std::vector<double>{4, 2, 1, 2, 4, 2, 1, 2, 4});
  EXPECT_EQ(s::plot_covariance_structure(cov, {"a", "b", "c"}).panel_count(), 2u);
  EXPECT_THROW((void)s::plot_covariance_structure(DenseMatrix<double>(2, 2, std::vector<double>{0, 0, 0, 1})), std::invalid_argument);
}

TEST(MixedModelPlots, CellMeansDifferencesUseTheCovariance) {
  s::MMRMFit f;
  f.coefficients = {1, 2, 1.5, 3};
  f.covariance = DenseMatrix<double>(4, 4, std::vector<double>{.04, .01, .005, 0, .01, .04, 0, .005, .005, 0, .04, .01, 0, .005, .01, .04});
  const auto m = s::mmrm_cell_means(f, {"placebo", "drug"}, {"wk1", "wk2"});
  EXPECT_DOUBLE_EQ(m.difference[1][0], 0.5);
  EXPECT_NEAR(m.difference_se[1][0], std::sqrt(.04 + .04 - 2 * .005), 1e-12);
  EXPECT_DOUBLE_EQ(m.difference[0][1], 0.0);
  const auto layout = s::plot_means_over_time(m);
  ASSERT_EQ(layout.panel_count(), 2u);
  EXPECT_EQ(nth(layout.panel(1), Kind::Line, 1).y, m.difference[1]);
}

TEST(MixedModelPlots, PanelAndRepeatedMeasures) {
  DenseMatrix<double> x(9, 1, std::vector<double>{1, 2, 3, 2, 3, 5, 0, 1, 1});
  const std::vector<double> y{2.1, 4, 6.2, 5, 7.1, 11, 1, 2.9, 3.2};
  const std::vector<std::int64_t> unit{1, 1, 1, 2, 2, 2, 3, 3, 3}, time{1, 2, 3, 1, 2, 3, 1, 2, 3};
  const auto fit = s::fit_two_way_fixed_effects(x, y, unit, time);
  const auto panel = s::plot_panel_effects(fit, y, x, unit, {"y", "x"});
  auto sorted = fit.unit_effects;
  std::ranges::sort(sorted);
  EXPECT_EQ(nth(panel.panel(0), Kind::Scatter).x, sorted);
  // Cousineau–Morey: with every subject shifted by a constant, the intervals have zero width.
  DenseMatrix<double> r(4, 3);
  for (std::size_t i = 0; i < 4; ++i)
    for (std::size_t j = 0; j < 3; ++j) r(i, j) = static_cast<double>(i) * 10 + static_cast<double>(j);
  const auto rm = s::plot_repeated_measures(r, {"a", "b", "c"});
  const auto& seg = nth(rm.panel(1), Kind::Segment);
  for (std::size_t j = 0; j < 3; ++j) EXPECT_NEAR(seg.y[2 * j], seg.y[2 * j + 1], 1e-12);
}
