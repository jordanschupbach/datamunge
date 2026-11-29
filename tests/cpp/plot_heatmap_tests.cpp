/// @file plot_heatmap_tests.cpp
/// @brief Checks colour scales, annotated heatmaps, colour bars and filled contours against the
///        values they draw.

#include <datamunge/plot/heatmap.hpp>

#include <gtest/gtest.h>

#include <cmath>
#include <string>
#include <vector>

namespace g = datamunge::graphics;
using Kind = datamunge::graphics::DataSeries::Kind;

namespace {
/// @brief Returns the series of a given kind, in order.
std::vector<g::DataSeries> of_kind(const g::RPlot& p, Kind k) {
  std::vector<g::DataSeries> out;
  for (const auto& s : p.series())
    if (s.kind == k) out.push_back(s);
  return out;
}
bool same(g::RGBA a, g::RGBA b) { return a.r == b.r && a.g == b.g && a.b == b.b; }
} // namespace

TEST(PlotHeatmap, SequentialScalePositionsAndEnds) {
  const auto s = g::ColorScale::sequential(2.0, 6.0, {g::RGBA{0, 0, 0}, g::RGBA{200, 100, 50}});
  EXPECT_DOUBLE_EQ(s.position(4.0), 0.5);
  EXPECT_DOUBLE_EQ(s.position(-10.0), 0.0);
  EXPECT_DOUBLE_EQ(s.position(10.0), 1.0);
  EXPECT_TRUE(same(s(4.0), g::RGBA{100, 50, 25}));
  EXPECT_TRUE(std::isnan(s.position(NAN)));
  EXPECT_TRUE(same(s(NAN), s.missing));
  EXPECT_DOUBLE_EQ(s.value_at(0.25), 3.0);
}

TEST(PlotHeatmap, DivergingScaleCentresLopsidedRanges) {
  const auto s = g::ColorScale::diverging(-1.0, 4.0, 0.0);
  EXPECT_DOUBLE_EQ(s.position(0.0), 0.5);
  EXPECT_DOUBLE_EQ(s.position(-0.5), 0.25);
  EXPECT_DOUBLE_EQ(s.position(2.0), 0.75);
  EXPECT_DOUBLE_EQ(s.value_at(s.position(3.0)), 3.0);
  const auto mid = s(0.0);
  EXPECT_EQ(mid.r, 247);
  EXPECT_THROW(g::ColorScale::diverging(1.0, 2.0, 0.0), std::invalid_argument);
  const auto f = g::ColorScale::fit_diverging({-0.25, 0.5});
  EXPECT_DOUBLE_EQ(f.low, -0.5);
  EXPECT_DOUBLE_EQ(f.high, 0.5);
}

TEST(PlotHeatmap, PrettyTicksAndFormatting) {
  const auto t = g::pretty_ticks(0.0, 10.0, 5);
  ASSERT_EQ(t.size(), 6u);
  EXPECT_DOUBLE_EQ(t[1], 2.0);
  const auto u = g::pretty_ticks(-0.37, 0.81, 4);
  for (double v : u) {
    EXPECT_GE(v, -0.37);
    EXPECT_LE(v, 0.81);
  }
  EXPECT_EQ(g::format_value(0.126, 2), "0.13");
  EXPECT_EQ(g::format_value(-0.0001, 2), "0");
  EXPECT_EQ(g::format_value(NAN), "NA");
}

TEST(PlotHeatmap, CellsCarryScaledColoursAndValues) {
  const std::vector<std::vector<double>> m{{1, 2, 3}, {4, 5, 6}};
  const auto scale = g::ColorScale::sequential(1.0, 6.0);
  auto plt = g::heatmap(m, {.row_labels = {"top", "bottom"}, .col_labels = {"a", "b", "c"}, .scale = scale,
                            .show_values = true, .color_bar = false});
  const auto polys = of_kind(plt, Kind::Polygon);
  ASSERT_EQ(polys.size(), 6u);
  // Row 0 is drawn at the top (y = 1), column j at x = j.
  EXPECT_DOUBLE_EQ(polys[0].x[0], -0.5);
  EXPECT_DOUBLE_EQ(polys[0].y[2], 1.5);
  for (std::size_t i = 0; i < 2; ++i)
    for (std::size_t j = 0; j < 3; ++j) EXPECT_TRUE(same(polys[i * 3 + j].color, scale(m[i][j])));
  const auto texts = of_kind(plt, Kind::Text);
  ASSERT_EQ(texts.size(), 6u);
  EXPECT_EQ(texts[0].label, "1");
  EXPECT_EQ(texts[5].label, "6");
  EXPECT_DOUBLE_EQ(texts[5].x[0], 2.0);
  EXPECT_DOUBLE_EQ(texts[5].y[0], 0.0);
  // Dark viridis low end gets white text, bright high end gets dark text.
  EXPECT_EQ(texts[0].color.r, 255);
  EXPECT_EQ(texts[5].color.r, 17);
  EXPECT_DOUBLE_EQ(plt.x_min(), -0.5);
  EXPECT_DOUBLE_EQ(plt.y_max(), 1.5);
  EXPECT_FALSE(plt.grid_visible());
  EXPECT_NE(plt.to_svg().find("bottom"), std::string::npos);
}

TEST(PlotHeatmap, NanCellsAndCustomText) {
  auto plt = g::heatmap({{NAN, 1.0}}, {.show_values = true, .color_bar = false});
  const auto texts = of_kind(plt, Kind::Text);
  ASSERT_EQ(texts.size(), 1u);
  EXPECT_EQ(texts[0].label, "1");
  auto custom = g::heatmap({{0.0, 1.0}}, {.cell_text = {{"x", "y"}}, .color_bar = false});
  EXPECT_EQ(of_kind(custom, Kind::Text)[1].label, "y");
  EXPECT_THROW(g::heatmap({{1, 2}, {3}}), std::invalid_argument);
  EXPECT_THROW(g::heatmap({{1, 2}}, {.row_labels = {"a", "b"}}), std::invalid_argument);
}

TEST(PlotHeatmap, ColorBarTicksSitAtScalePositions) {
  const auto scale = g::ColorScale::sequential(0.0, 1.0);
  auto plt = g::RPlot::create().points({0.0, 10.0}, {0.0, 1.0});
  g::add_color_bar(plt, scale, {.ticks = {0.0, 0.5, 1.0}, .steps = 4});
  EXPECT_GT(plt.x_max(), 10.0);
  const auto polys = of_kind(plt, Kind::Polygon);
  ASSERT_EQ(polys.size(), 5u);  // four steps and the outline
  EXPECT_TRUE(same(polys[0].color, scale(0.125)));
  EXPECT_TRUE(same(polys[3].color, scale(0.875)));
  std::vector<std::string> labels;
  for (const auto& t : of_kind(plt, Kind::Text)) labels.push_back(t.label);
  EXPECT_EQ(labels, (std::vector<std::string>{"0", "0.5", "1"}));
  EXPECT_DOUBLE_EQ(of_kind(plt, Kind::Text)[1].y[0], 0.5);
  auto empty = g::RPlot::create();
  EXPECT_THROW(g::add_color_bar(empty, scale), std::invalid_argument);
}

TEST(PlotHeatmap, FilledContourBandsMatchTheSurface) {
  // z = x + y on [0, 2]^2 with levels at 0, 1, 2, 3, 4.
  const std::vector<double> x{0, 1, 2}, y{0, 1, 2};
  std::vector<std::vector<double>> z(3, std::vector<double>(3));
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) z[i][j] = x[i] + y[j];
  const std::vector<double> levels{0, 1, 2, 3, 4};
  const auto scale = g::ColorScale::sequential(0.0, 4.0);
  auto plt = g::RPlot::create();
  g::add_filled_contours(plt, x, y, z, {.levels = levels, .scale = scale});
  for (const auto& s : of_kind(plt, Kind::Polygon)) {
    // Each rectangle's colour is the band of the surface at the centre of its first fine cell.
    const double cx = s.x[0] + 0.125, cy = s.y[0] + 0.125;
    const auto band = g::contour_band(levels, cx + cy);
    EXPECT_TRUE(same(s.color, scale(0.5 * (levels[band] + levels[band + 1])))) << cx << "," << cy;
  }
  EXPECT_EQ(of_kind(plt, Kind::Segment).size(), 3u);  // interior levels 1, 2, 3
  EXPECT_EQ(g::contour_band(levels, -5.0), 0u);
  EXPECT_EQ(g::contour_band(levels, 4.0), 3u);
  EXPECT_THROW(g::add_filled_contours(plt, x, y, z, {.levels = {1, 0}}), std::invalid_argument);
}

TEST(PlotHeatmap, ContrastingTextFollowsLuminance) {
  EXPECT_EQ(g::contrasting_text(g::RGBA{250, 250, 250}).r, 17);
  EXPECT_EQ(g::contrasting_text(g::RGBA{20, 20, 60}).r, 255);
}
