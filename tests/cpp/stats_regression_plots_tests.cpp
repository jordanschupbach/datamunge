/// @file stats_regression_plots_tests.cpp
/// @brief Checks regression evaluation figures against directly computed values.

#include <datamunge/stats/regression_plots.hpp>
#include <datamunge/stats/random_forest_regressor.hpp>

#include <gtest/gtest.h>

#include <cmath>
#include <random>

namespace s = datamunge::stats;
using Kind = datamunge::graphics::DataSeries::Kind;

TEST(RegressionPlots, SummaryAndPredictedVsActual) {
  const std::vector<double> o{1, 2, 3, 4, NAN}, p{1.5, 2, 2, 5, 3};
  const auto sm = s::regression_summary(o, p);
  EXPECT_EQ(sm.n, 4u);
  EXPECT_DOUBLE_EQ(sm.rmse, std::sqrt((0.25 + 0 + 1 + 1) / 4));
  EXPECT_DOUBLE_EQ(sm.mae, 2.5 / 4);
  EXPECT_DOUBLE_EQ(sm.r2, 1 - 2.25 / 5);
  EXPECT_DOUBLE_EQ(sm.bias, (-0.5 + 0 + 1 - 1) / 4);
  const auto plot = s::plot_predicted_vs_actual(o, p);
  EXPECT_EQ(plot.series()[0].x, (std::vector<double>{1, 2, 3, 4}));
  EXPECT_EQ(plot.series()[0].y, (std::vector<double>{1.5, 2, 2, 5}));
  // Identity line runs along y = x.
  EXPECT_EQ(plot.series()[1].x, plot.series()[1].y);
  const auto res = s::plot_residuals_vs_fitted(o, p);
  EXPECT_EQ(res.series()[0].y, (std::vector<double>{-0.5, 0, 1, -1}));
  EXPECT_THROW(s::regression_summary({NAN}, {1}), std::invalid_argument);
}

TEST(RegressionPlots, RegressorMembersUseSharedImplementation) {
  datamunge::dstruct::DataFrame d;
  std::vector<double> x, y;
  for (int i = 0; i < 40; ++i) x.push_back(i / 4.0), y.push_back(std::sin(i / 4.0) + 0.1 * (i % 3));
  d.add_column("x", x), d.add_column("y", y);
  const s::RandomForestRegressor rf(d, "y ~ x");
  const auto plot = rf.plot_residuals_vs_fitted();
  ASSERT_GE(plot.series().size(), 2u);
  EXPECT_EQ(plot.series()[1].label, "lowess");
  EXPECT_EQ(plot.series()[0].x, rf.plot_predicted_vs_actual().series()[0].y);
  EXPECT_EQ(plot.series()[0].x.size(), 40u);
  for (std::size_t i = 0; i < 40; ++i)
    EXPECT_DOUBLE_EQ(plot.series()[0].y[i], y[i] - plot.series()[0].x[i]);
}

TEST(RegressionPlots, ResidualDistributionIsADensity) {
  std::mt19937 gen(3);
  std::normal_distribution<double> z(0, 2);
  std::vector<double> r(500);
  for (auto& v : r) v = z(gen);
  const auto plot = s::plot_residual_distribution(r, 20);
  double area = 0;
  for (const auto& sr : plot.series())
    if (sr.kind == Kind::Polygon) area += (sr.x[1] - sr.x[0]) * sr.y[2];
  EXPECT_NEAR(area, 1.0, 1e-9);
  const auto fig = s::plot_residuals_by_predictor({r, r}, {"a", "b"}, r, 2);
  EXPECT_EQ(fig.panel_count(), 2u);
}

TEST(RegressionPlots, RecAreaEqualsMeanAbsoluteError) {
  const std::vector<double> o{0, 1, 2, 3, 4, 5}, p{0.5, 1, 1, 3.2, 6, 5.1};
  const auto rec = s::rec_curve(o, p);
  double mae = 0;
  for (std::size_t i = 0; i < o.size(); ++i) mae += std::abs(o[i] - p[i]) / 6;
  EXPECT_NEAR(rec.area_over, mae, 1e-12);
  EXPECT_DOUBLE_EQ(rec.accuracy.front(), 1.0 / 6);   // one exact prediction
  EXPECT_DOUBLE_EQ(rec.accuracy.back(), 1.0);
  const auto sq = s::rec_curve(o, p, true);
  double mse = 0;
  for (std::size_t i = 0; i < o.size(); ++i) mse += (o[i] - p[i]) * (o[i] - p[i]) / 6;
  EXPECT_NEAR(sq.area_over, mse, 1e-12);
}

TEST(RegressionPlots, CoverageOfCalibratedNormalIntervals) {
  std::mt19937 gen(5);
  std::normal_distribution<double> z;
  std::vector<double> obs(4000), mean(4000, 0.0), sd(4000, 1.0);
  for (auto& v : obs) v = z(gen);
  const auto c = s::coverage_curve(obs, s::normal_intervals(mean, sd), {0.5, 0.9});
  EXPECT_NEAR(c.observed[0], 0.5, 0.03);
  EXPECT_NEAR(c.observed[1], 0.9, 0.02);
  EXPECT_NEAR(c.mean_width[1], 2 * 1.6448536, 1e-6);
  const auto plot = s::plot_prediction_intervals({0, 5, 1}, {0, 1, 2}, {-1, 0, 0}, {1, 2, 3});
  EXPECT_EQ(plot.subtitle_text(), "2 of 3 inside (66.7%)");
  // Ordered by prediction: the outlier (observed 5, prediction 1) is rank 2.
  bool found = false;
  for (const auto& sr : plot.series())
    if (sr.label == "outside") found = sr.x == std::vector<double>{2} && sr.y == std::vector<double>{5};
  EXPECT_TRUE(found);
}

TEST(RegressionPlots, FitBandsAndSurface) {
  const auto plot = s::plot_fit_bands({0.5, 1.5, 1.0}, {0.4, 3.0, 1.0},
      {.x = {0, 1, 2}, .fit = {0, 1, 2}, .confidence_lower = {-.1, .9, 1.9}, .confidence_upper = {.1, 1.1, 2.1},
       .prediction_lower = {-1, 0, 1}, .prediction_upper = {1, 2, 3}}, "x", "y");
  // (1.5, 3.0): band upper at 1.5 is 2.5, so it is outside.
  EXPECT_EQ(plot.subtitle_text(), "2 of 3 observations inside the prediction band");
  EXPECT_THROW(s::plot_fit_bands({}, {}, {.x = {1, 0}, .fit = {0, 0}}), std::invalid_argument);
  const auto surf = s::plot_fitted_surface([](double a, double b) { return a * b; }, {0, 1, 0, 1}, {0.5, 1}, {0.5, 1}, {0.25, 1}, 12);
  // The observation markers are filled on the same scale as the surface.
  const auto& pts = surf.series().back();
  ASSERT_EQ(pts.point_colors.size(), 2u);
  EXPECT_NE(pts.point_colors[0].r, pts.point_colors[1].r);
}
