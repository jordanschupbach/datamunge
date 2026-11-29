/// @file plot_interval_field_tests.cpp
/// @brief Checks fan charts, interval plots, step ribbons, rootograms, small multiples, vector
///        fields, streamlines and biplot arrows against their inputs.

#include <datamunge/plot/fields.hpp>
#include <datamunge/plot/interval_layers.hpp>

#include <gtest/gtest.h>

#include <cmath>

namespace g = datamunge::graphics;
using Kind = g::DataSeries::Kind;

TEST(PlotIntervals, FanDrawsWidestBandFirst) {
  auto plt = g::RPlot::create();
  g::add_fan(plt, {0, 1}, {1, 1}, {{.level = 0.5, .lower = {0.5, 0.5}, .upper = {1.5, 1.5}},
                                    {.level = 0.9, .lower = {0, 0}, .upper = {2, 2}}});
  const auto& s = plt.series();
  ASSERT_EQ(s.size(), 3u);
  EXPECT_DOUBLE_EQ(*std::max_element(s[0].y.begin(), s[0].y.end()), 2.0);  // 90% first
  EXPECT_DOUBLE_EQ(*std::max_element(s[1].y.begin(), s[1].y.end()), 1.5);
  EXPECT_LT(s[0].color.alpha, s[1].color.alpha);
  EXPECT_EQ(plt.legend_entries()[0].label, "90%");
  EXPECT_EQ(s[2].kind, Kind::Line);
  EXPECT_THROW(g::add_fan(plt, {0, 1}, {1, 1}, {{.level = 0.5, .lower = {2, 0}, .upper = {1, 1}}}), std::invalid_argument);
}

TEST(PlotIntervals, IntervalPlotRowsFollowSortedEstimates) {
  const std::vector<double> est{0.3, -0.5, 0.1}, lo{0.1, -0.9, -0.2}, hi{0.6, -0.1, 0.4};
  const auto plt = g::interval_plot(est, lo, hi, {.labels = {"a", "b", "c"}, .inner_lower = {0.2, -0.7, 0},
                                                  .inner_upper = {0.4, -0.3, 0.2}, .sort = true, .reference = 0});
  // Rows from the bottom: b (-0.5), c (0.1), a (0.3).
  const auto& outer = plt.series()[0];
  ASSERT_EQ(outer.kind, Kind::Segment);
  EXPECT_DOUBLE_EQ(outer.x[0], -0.9);
  EXPECT_DOUBLE_EQ(outer.x[1], -0.1);
  EXPECT_DOUBLE_EQ(outer.x[4], 0.1);
  EXPECT_DOUBLE_EQ(outer.y[4], 2.0);
  const auto& pts = plt.series()[2];
  EXPECT_EQ(pts.x, (std::vector<double>{-0.5, 0.1, 0.3}));
  EXPECT_EQ(plt.reference_lines().size(), 1u);
  EXPECT_THROW(g::interval_plot({1}, {2}, {3}), std::invalid_argument);
}

TEST(PlotIntervals, StepRibbonTracesEachStep) {
  auto plt = g::RPlot::create();
  g::add_step_ribbon(plt, {0, 2}, {0.5, 0.2}, {0.9, 0.6}, 5.0);
  const auto& p = plt.series()[0];
  EXPECT_EQ(p.x, (std::vector<double>{0, 2, 2, 5, 5, 2, 2, 0}));
  EXPECT_EQ(p.y, (std::vector<double>{0.9, 0.9, 0.6, 0.6, 0.2, 0.2, 0.5, 0.5}));
  EXPECT_THROW(g::add_step_ribbon(plt, {0, 1}, {1, 0}, {0, 1}), std::invalid_argument);
}

TEST(PlotIntervals, RootogramBarsUseSquareRoots) {
  const std::vector<double> k{0, 1, 2}, obs{16, 4, 1}, exp{9, 9, 1};
  const auto hang = g::rootogram(k, obs, exp);
  // Count 0: hangs from sqrt(9) = 3 down by sqrt(16) = 4, to -1.
  EXPECT_DOUBLE_EQ(hang.series()[0].y[0], -1.0);
  EXPECT_DOUBLE_EQ(hang.series()[0].y[2], 3.0);
  EXPECT_DOUBLE_EQ(hang.series()[1].y[0], 1.0);
  const auto& curve = hang.series()[3];
  EXPECT_EQ(curve.y, (std::vector<double>{3, 3, 1}));
  const auto stand = g::rootogram(k, obs, exp, g::RootogramStyle::standing);
  EXPECT_DOUBLE_EQ(stand.series()[0].y[2], 4.0);
  const auto susp = g::rootogram(k, obs, exp, g::RootogramStyle::suspended);
  EXPECT_DOUBLE_EQ(susp.series()[0].y[0], -1.0);
  EXPECT_DOUBLE_EQ(susp.series()[0].y[2], 0.0);
  EXPECT_THROW(g::rootogram(k, {1, -1, 0}, exp), std::invalid_argument);
}

TEST(PlotIntervals, SmallMultiplesShareLimits) {
  const auto fig = g::small_multiples({0, 1, 10, 11}, {0, 1, 5, 20}, {"a", "a", "b", "b"}, {.columns = 2});
  ASSERT_EQ(fig.panel_count(), 2u);
  const auto& a = fig.panel(0);
  const auto& b = fig.panel(1);
  EXPECT_DOUBLE_EQ(a.x_min(), b.x_min());
  EXPECT_DOUBLE_EQ(a.y_max(), b.y_max());
  EXPECT_LT(a.x_min(), 0.0);
  EXPECT_GT(a.y_max(), 20.0);
  EXPECT_EQ(a.title_text(), "a");
  EXPECT_THROW(g::small_multiples({}, [](g::RPlot&, std::size_t) {}), std::invalid_argument);
}

TEST(PlotFields, VectorFieldScalesLongestArrowToCell) {
  auto plt = g::RPlot::create();
  const auto f = [](double x, double y) { return std::array<double, 2>{2 * x, y}; };
  const double s = g::add_vector_field(plt, f, {0, 4, 0, 4}, 4, {0, 0, 0}, 1.0);
  const auto& seg = plt.series()[0];
  // Longest field vector at centre (3.5, 3.5) is (7, 3.5): length in cell units = sqrt(49+12.25).
  EXPECT_NEAR(s, 1.0 / std::sqrt(49 + 12.25), 1e-12);
  double longest = 0;
  for (std::size_t i = 0; i + 1 < seg.x.size(); i += 6) longest = std::max(longest, std::hypot(seg.x[i + 1] - seg.x[i], seg.y[i + 1] - seg.y[i]));
  EXPECT_NEAR(longest, 1.0, 1e-9);
}

TEST(PlotFields, StreamlinesFollowCircularFlow) {
  const auto rot = [](double x, double y) { return std::array<double, 2>{-y, x}; };
  const auto path = g::streamline(rot, {1, 0}, {-2, 2, -2, 2}, 0.01, 300);
  for (std::size_t k = 0; k < path[0].size(); ++k) EXPECT_NEAR(std::hypot(path[0][k], path[1][k]), 1.0, 1e-8);
  EXPECT_EQ(path[0].size(), 301u);
  EXPECT_NEAR(std::atan2(path[1].back(), path[0].back()), 3.0, 1e-8);
  // Leaves the box: a uniform flow stops at the edge.
  const auto out = g::streamline([](double, double) { return std::array<double, 2>{1, 0}; }, {0, 0}, {-1, 1, -1, 1}, 0.3);
  EXPECT_LE(out[0].back(), 1.0);
  EXPECT_GT(out[0].back() + 0.3, 1.0);
  auto plt = g::RPlot::create();
  EXPECT_EQ(g::add_streamlines(plt, rot, {-1, 1, -1, 1}, 3), 8u);  // the centre seed is a fixed point
}

TEST(PlotFields, BiplotArrowsUseSharedScale) {
  const double s = g::biplot_scale({{3, 4}, {-1, 0}}, {{0.6, 0.8}, {0.1, 0}}, 0.5);
  EXPECT_DOUBLE_EQ(s, 2.5);
  auto plt = g::RPlot::create();
  g::add_biplot_arrows(plt, {{0.6, 0.8}}, {"v"}, s);
  const auto& a = plt.series()[0];
  EXPECT_DOUBLE_EQ(a.x[1], 1.5);
  EXPECT_DOUBLE_EQ(a.y[1], 2.0);
  EXPECT_EQ(plt.series()[1].label, "v");
}
