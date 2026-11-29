/// @file plot_graph_charts_tests.cpp
/// @brief Checks dendrograms, network layouts, Sankey/alluvial diagrams, UpSet plots and
///        correlation plots against their inputs.

#include <datamunge/plot/graph_charts.hpp>

#include <gtest/gtest.h>

#include <cmath>

namespace g = datamunge::graphics;
using Kind = g::DataSeries::Kind;

TEST(PlotGraphCharts, AverageLinkageMatchesHandComputation) {
  // Points on a line at 0, 1, 5, 6: pairs merge at 1, then the two pairs at mean distance 5.
  std::vector<double> x{0, 1, 5, 6};
  std::vector<std::vector<double>> d(4, std::vector<double>(4));
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 4; ++j) d[i][j] = std::abs(x[i] - x[j]);
  const auto m = g::average_linkage(d);
  ASSERT_EQ(m.size(), 3u);
  EXPECT_EQ(m[0].left, 0u);
  EXPECT_EQ(m[0].right, 1u);
  EXPECT_DOUBLE_EQ(m[0].height, 1.0);
  EXPECT_EQ(m[1].left, 2u);
  EXPECT_DOUBLE_EQ(m[2].height, (5 + 6 + 4 + 5) / 4.0);
  EXPECT_EQ(g::dendrogram_order(m), (std::vector<std::size_t>{0, 1, 2, 3}));
  EXPECT_EQ(g::cut_dendrogram(m, 2.0), (std::vector<std::size_t>{0, 0, 1, 1}));
  EXPECT_EQ(g::cut_dendrogram(m, 0.5), (std::vector<std::size_t>{0, 1, 2, 3}));
  EXPECT_THROW(g::dendrogram_order({{.left = 0, .right = 0, .height = 1}}), std::invalid_argument);
}

TEST(PlotGraphCharts, DendrogramLinksSitAtMergeHeights) {
  const std::vector<g::DendrogramMerge> m{{0, 1, 1.0}, {2, 3, 1.5}, {4, 5, 5.0}};
  const auto p = g::dendrogram(m, {.labels = {"a", "b", "c", "d"}, .cut_height = 3.0});
  // Two coloured clusters and one uncoloured top link.
  std::size_t layers = 0;
  double top = 0;
  for (const auto& s : p.series()) {
    if (s.kind != Kind::Segment) continue;
    ++layers;
    for (double y : s.y) top = std::max(top, y);
  }
  EXPECT_EQ(layers, 3u);
  EXPECT_DOUBLE_EQ(top, 5.0);
  EXPECT_EQ(p.reference_lines().size(), 1u);
  EXPECT_DOUBLE_EQ(p.reference_lines()[0].value, 3.0);
  const auto hz = g::dendrogram(m, {.horizontal = true});
  double xmax = 0;
  for (const auto& s : hz.series())
    for (double v : s.x) xmax = std::max(xmax, v);
  EXPECT_DOUBLE_EQ(xmax, 5.0);
}

TEST(PlotGraphCharts, NetworkLayouts) {
  const auto circ = g::network_layout(std::vector<std::vector<double>>(4, std::vector<double>(4, 0.0)), g::NetworkLayout::circular);
  for (const auto& p : circ) EXPECT_NEAR(std::hypot(p[0], p[1]), 1.0, 1e-12);
  // Chain a -> b -> c plus a -> c: layers 0, 1, 2.
  const std::vector<std::vector<double>> dag{{0, 1, 1}, {0, 0, 1}, {0, 0, 0}};
  const auto lay = g::network_layout(dag, g::NetworkLayout::layered);
  EXPECT_DOUBLE_EQ(lay[0][0], 0.0);
  EXPECT_DOUBLE_EQ(lay[1][0], 1.0);
  EXPECT_DOUBLE_EQ(lay[2][0], 2.0);
  EXPECT_THROW(g::network_layout({{0, 1}, {1, 0}}, g::NetworkLayout::layered), std::invalid_argument);
  // Force layout: two tight cliques joined by one weak edge end up apart.
  std::vector<std::vector<double>> a(6, std::vector<double>(6, 0.0));
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      if (i != j) a[i][j] = a[i + 3][j + 3] = 1.0;
  a[2][3] = a[3][2] = 0.1;
  const auto f = g::network_layout(a, g::NetworkLayout::force, 3);
  auto dist = [&](int i, int j) { return std::hypot(f[i][0] - f[j][0], f[i][1] - f[j][1]); };
  EXPECT_LT(dist(0, 1), dist(0, 4));
  EXPECT_LT(dist(4, 5), dist(1, 5));
  const auto plot = g::network_plot(a, {.labels = {"a", "b", "c", "d", "e", "f"}});
  std::size_t edges = 0;
  for (const auto& s : plot.series()) edges += s.kind == Kind::Segment;
  EXPECT_EQ(edges, 7u);
}

TEST(PlotGraphCharts, SankeyBandsConserveFlow) {
  const auto p = g::sankey({{"a", "b"}, {"x", "y"}}, {{0, 0, 0, 3}, {0, 0, 1, 1}, {0, 1, 1, 4}});
  // Flow bands come first: three polygons whose left-end heights are proportional to 3, 1, 4.
  std::vector<double> widths;
  for (std::size_t k = 0; k < 3; ++k) {
    const auto& s = p.series()[k];
    const std::size_t m = s.y.size() / 2;
    widths.push_back(s.y[0] - s.y[2 * m - 1]);
  }
  EXPECT_NEAR(widths[0] / widths[1], 3.0, 1e-9);
  EXPECT_NEAR(widths[2] / widths[1], 4.0, 1e-9);
  EXPECT_THROW(g::sankey({{"a"}, {"x"}}, {{0, 0, 1, 1}}), std::invalid_argument);
  const auto al = g::alluvial({{"k1", "k1", "k2", "k2"}, {"A", "B", "B", "B"}}, {"cluster", "class"});
  std::size_t bands = 0;
  for (const auto& s : al.series()) bands += s.kind == Kind::Polygon && s.color.alpha < 0.5;
  EXPECT_EQ(bands, 3u);  // k1->A, k1->B, k2->B
}

TEST(PlotGraphCharts, UpsetCountsExclusiveIntersections) {
  const std::vector<std::vector<bool>> m{{true, false, false}, {true, true, false}, {true, true, false},
                                         {false, false, true}, {false, false, false}, {true, false, false},
                                         {true, false, false}};
  const auto in = g::upset_intersections(m);
  ASSERT_EQ(in.size(), 3u);
  EXPECT_EQ(in[0].count, 3u);
  EXPECT_EQ(in[0].members, (std::vector<bool>{true, false, false}));
  EXPECT_EQ(in[1].count, 2u);
  EXPECT_EQ(in[2].count, 1u);
  const auto p = g::upset_plot(m, {"A", "B", "C"});
  std::vector<std::string> texts;
  for (const auto& s : p.series())
    if (s.kind == Kind::Text) texts.push_back(s.label);
  EXPECT_NE(std::ranges::find(texts, "5"), texts.end());  // |A| = 5
  EXPECT_THROW(g::upset_plot(m, {"A"}), std::invalid_argument);
}

TEST(PlotGraphCharts, CorrelationPlotGlyphsEncodeR) {
  const std::vector<std::vector<double>> r{{1, 0.25, -0.64}, {0.25, 1, 0}, {-0.64, 0, 1}};
  const auto sq = g::correlation_plot(r, {"a", "b", "c"}, {.glyph = g::CorrelationGlyph::square, .color_bar = false});
  // Cell (0, 1): half-side 0.45 * sqrt(0.25).
  const auto& cell = sq.series()[1];
  EXPECT_NEAR(cell.x[1] - cell.x[0], 2 * 0.45 * 0.5, 1e-12);
  const auto scale = g::ColorScale::diverging(-1, 1, 0);
  EXPECT_EQ(sq.series()[2].color.b, scale(-0.64).b);
  const auto ord = g::correlation_order(r, true);
  EXPECT_EQ(ord.size(), 3u);
  const auto el = g::correlation_plot(r, {"a", "b", "c"}, {.glyph = g::CorrelationGlyph::ellipse, .color_bar = false});
  // Off-diagonal ellipse for r = 0.25 has its long axis along y = x: spread along x+y exceeds x−y.
  const auto& e = el.series()[1];
  double sp = 0, sm = 0;
  for (std::size_t k = 0; k < e.x.size(); ++k) {
    const double u = e.x[k] - 1, v = e.y[k] - 2;
    sp = std::max(sp, std::abs(u + v)), sm = std::max(sm, std::abs(u - v));
  }
  EXPECT_GT(sp, sm);
  const auto withp = g::correlation_plot(r, {"a", "b", "c"},
                                         {.p_values = {{0, 0.5, 0.01}, {0.5, 0, 0.9}, {0.01, 0.9, 0}}, .color_bar = false});
  EXPECT_EQ(withp.series().back().x.size(), 4u * 4u / 2u * 2u);  // 4 crossed cells, 2 segments each
}
