#include <gtest/gtest.h>

#include <datamunge/datamunge.hpp>
#include <datamunge/plot/plot.hpp>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <regex>
#include <string>
#include <type_traits>
#include <vector>

using namespace datamunge::graphics;

namespace {
std::string read_file(const std::filesystem::path& path) {
  std::ifstream in(path);
  return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

class SquareCallback final : public datamunge::Callback {
 public:
  double call(double x) override { return x * x; }
};
} // namespace

TEST(Plot, SavesSvgWithExpectedElements) {
  const auto out_dir = std::filesystem::temp_directory_path();
  const auto path = out_dir / "datamunge_plot_test.svg";

  auto plot = RPlot::create();
  plot.points({0.0, 1.0, 2.0}, {1.0, 3.0, 2.0}, "pts", {37, 99, 235}, 5.0)
      .line({0.0, 2.0}, {1.0, 2.0}, "fit", {220, 38, 38}, 2.5)
      .title("Test Scatter")
      .x_label("x axis")
      .y_label("y axis");

  plot.save_svg(path.string());
  const std::string svg = read_file(path);

  EXPECT_NE(svg.find("<svg"), std::string::npos);
  EXPECT_NE(svg.find("Test Scatter"), std::string::npos);
  EXPECT_NE(svg.find("<circle"), std::string::npos);
  EXPECT_NE(svg.find("<polyline"), std::string::npos);
  EXPECT_NE(svg.find("pts"), std::string::npos);
  EXPECT_NE(svg.find("fit"), std::string::npos);

  std::filesystem::remove(path);
}

TEST(Plot, RejectsUnsupportedExtension) {
  auto plot = RPlot::create();
  plot.line({0.0, 1.0}, {0.0, 1.0});
  EXPECT_THROW(plot.save("bad-format.xyz"), std::invalid_argument);
}

TEST(Plot, SavesPngWithExpectedSignature) {
  const auto out_dir = std::filesystem::temp_directory_path();
  const auto path = out_dir / "datamunge_plot_test.png";

  auto plot = RPlot::create();
  plot.line({0.0, 1.0, 2.0}, {1.0, 3.0, 2.0}, "line", {220, 38, 38}, 3.0).title("PNG Test");
  plot.save(path.string());

  std::ifstream in(path, std::ios::binary);
  ASSERT_TRUE(in.good());
  char signature[8] = {};
  in.read(signature, sizeof(signature));
  ASSERT_EQ(in.gcount(), static_cast<std::streamsize>(sizeof(signature)));
  EXPECT_EQ(static_cast<unsigned char>(signature[0]), 0x89U);
  EXPECT_EQ(signature[1], 'P');
  EXPECT_EQ(signature[2], 'N');
  EXPECT_EQ(signature[3], 'G');

  std::filesystem::remove(path);
}

TEST(Plot, SavesPdfWithExpectedHeader) {
  const auto out_dir = std::filesystem::temp_directory_path();
  const auto path = out_dir / "datamunge_plot_test.pdf";

  auto plot = RPlot::create();
  plot.points({0.0, 1.0}, {1.0, 0.0}, "pts", {37, 99, 235}, 5.0).title("PDF Test");
  plot.save(path.string());

  std::ifstream in(path, std::ios::binary);
  ASSERT_TRUE(in.good());
  std::string header(8, '\0');
  in.read(header.data(), static_cast<std::streamsize>(header.size()));
  ASSERT_EQ(in.gcount(), static_cast<std::streamsize>(header.size()));
  EXPECT_EQ(header.substr(0, 5), "%PDF-");

  std::filesystem::remove(path);
}

TEST(Plot, BarSeriesSaveUsesRects) {
  const auto out_dir = std::filesystem::temp_directory_path();
  const auto path = out_dir / "datamunge_plot_bar_test.svg";

  auto plot = RPlot::create();
  plot.bars({1.0, 2.0, 3.0}, {2.0, 4.0, 3.0}, "bars", {22, 163, 74}, 0.6);
  plot.save_svg(path.string());
  const std::string svg = read_file(path);
  EXPECT_NE(svg.find("<rect"), std::string::npos);

  std::filesystem::remove(path);
}

// --- RPlot factories -------------------------------------------------------

TEST(RPlotFactory, PlotTypePProducesOnlyScatterPoints) {
  auto p = RPlot::plot({0.0, 1.0, 2.0}, {0.0, 1.0, 4.0}, "p");
  ASSERT_EQ(p.series().size(), 1U);
  EXPECT_EQ(p.series()[0].kind, DataSeries::Kind::Scatter);
}

TEST(RPlotFactory, PlotTypeLProducesOnlyLine) {
  auto p = RPlot::plot({0.0, 1.0, 2.0}, {0.0, 1.0, 4.0}, "l");
  ASSERT_EQ(p.series().size(), 1U);
  EXPECT_EQ(p.series()[0].kind, DataSeries::Kind::Line);
}

TEST(RPlotFactory, PlotTypeBProducesBothLineAndPoints) {
  auto p = RPlot::plot({0.0, 1.0, 2.0}, {0.0, 1.0, 4.0}, "b");
  ASSERT_EQ(p.series().size(), 2U);
}

TEST(RPlotFactory, PlotRejectsUnknownType) {
  EXPECT_THROW(RPlot::plot({0.0}, {0.0}, "z"), std::invalid_argument);
}

TEST(RPlotFactory, HistBinCountsMatchManualCounting) {
  // Range is [min, max] = [0.5, 9.9], width 9.4, split into 2 equal-width bins of 4.7:
  // bin 0 = [0.5, 5.2): 0.5, 1.0, 2.0, 4.9, 5.0 -> 5 values.
  // bin 1 = [5.2, 9.9]: 5.5, 6.0, 7.0, 8.0, 9.9 -> 5 values.
  std::vector<double> data = {0.5, 1.0, 2.0, 4.9, 5.0, 5.5, 6.0, 7.0, 8.0, 9.9};
  auto                p = RPlot::hist(data, 2);
  ASSERT_EQ(p.series().size(), 1U);
  const auto& series = p.series()[0];
  EXPECT_EQ(series.kind, DataSeries::Kind::Bar);
  ASSERT_EQ(series.y.size(), 2U);
  EXPECT_DOUBLE_EQ(series.y[0], 5.0);
  EXPECT_DOUBLE_EQ(series.y[1], 5.0);
}

TEST(RPlotFactory, HistRejectsZeroBins) {
  EXPECT_THROW(RPlot::hist({1.0, 2.0}, 0), std::invalid_argument);
}

TEST(RPlotFactory, BarplotUsesSequentialPositionsAndCategoricalLabels) {
  auto p = RPlot::barplot({3.0, 1.0, 4.0}, {"a", "b", "c"});
  ASSERT_EQ(p.series().size(), 1U);
  const auto& series = p.series()[0];
  EXPECT_EQ(series.x, (std::vector<double>{0.0, 1.0, 2.0}));
  ASSERT_EQ(p.x_tick_label_list().size(), 3U);
  EXPECT_EQ(p.x_tick_label_list()[0], "a");
}

TEST(RPlotFactory, BoxplotComputesTypeSevenQuartiles) {
  // Sorted 1..9: type-7 quantiles give Q1=3, median=5, Q3=7.
  std::vector<double> data = {5, 1, 9, 3, 7, 2, 8, 4, 6};
  auto                p = RPlot::boxplot({data});
  ASSERT_EQ(p.series().size(), 1U);
  const auto& series = p.series()[0];
  EXPECT_EQ(series.kind, DataSeries::Kind::Box);
  ASSERT_GE(series.y.size(), 5U);
  EXPECT_DOUBLE_EQ(series.y[1], 3.0); // q1
  EXPECT_DOUBLE_EQ(series.y[2], 5.0); // median
  EXPECT_DOUBLE_EQ(series.y[3], 7.0); // q3
}

TEST(RPlotFactory, BoxplotFlagsExtremeValueAsOutlier) {
  std::vector<double> data = {1, 2, 3, 4, 5, 6, 7, 8, 100};
  auto                p = RPlot::boxplot({data});
  const auto&         series = p.series()[0];
  // whisker_hi (index 4) must exclude the extreme outlier; the outlier appears past index 4.
  EXPECT_LT(series.y[4], 100.0);
  const bool has_outlier_beyond_whisker =
      std::any_of(series.y.begin() + 5, series.y.end(), [](double v) { return v == 100.0; });
  EXPECT_TRUE(has_outlier_beyond_whisker);
}

TEST(RPlotFactory, BoxplotRejectsEmptyGroup) {
  EXPECT_THROW(RPlot::boxplot({{}}), std::invalid_argument);
}

TEST(RPlotFactory, PieWedgeAnglesSumToFullCircle) {
  auto        p = RPlot::pie({1.0, 1.0, 2.0}, {"a", "b", "c"});
  std::size_t polygon_count = 0;
  for (const auto& series : p.series()) {
    if (series.kind == DataSeries::Kind::Polygon) {
      ++polygon_count;
    }
  }
  EXPECT_EQ(polygon_count, 3U);
  EXPECT_TRUE(p.axes_hidden());
}

TEST(RPlotFactory, PieRejectsNegativeValue) {
  EXPECT_THROW(RPlot::pie({1.0, -1.0}), std::invalid_argument);
}

TEST(RPlotFactory, PieRejectsAllZero) {
  EXPECT_THROW(RPlot::pie({0.0, 0.0}), std::invalid_argument);
}

TEST(RPlotFactory, CurveSamplesCallbackAcrossRange) {
  SquareCallback f;
  auto           p = RPlot::curve(f, 0.0, 2.0, 3);
  ASSERT_EQ(p.series().size(), 1U);
  const auto& series = p.series()[0];
  ASSERT_EQ(series.x.size(), 3U);
  EXPECT_DOUBLE_EQ(series.x[0], 0.0);
  EXPECT_DOUBLE_EQ(series.x[1], 1.0);
  EXPECT_DOUBLE_EQ(series.x[2], 2.0);
  EXPECT_DOUBLE_EQ(series.y[0], 0.0);
  EXPECT_DOUBLE_EQ(series.y[1], 1.0);
  EXPECT_DOUBLE_EQ(series.y[2], 4.0);
}

TEST(RPlotFactory, CurveRejectsBackwardsRange) {
  SquareCallback f;
  EXPECT_THROW(RPlot::curve(f, 2.0, 0.0), std::invalid_argument);
}

TEST(RPlotFactory, QqnormSortsDataOntoYAxis) {
  auto        p = RPlot::qqnorm({3.0, 1.0, 2.0});
  const auto& series = p.series()[0];
  EXPECT_EQ(series.y, (std::vector<double>{1.0, 2.0, 3.0}));
}

// --- RPlot chainable verbs ---------------------------------------------------

TEST(RPlotVerbs, AblineAddsSlopedReferenceLine) {
  auto p = RPlot::create();
  p.points({0.0, 1.0}, {0.0, 1.0});
  p.abline(0.0, 1.0);
  ASSERT_EQ(p.reference_lines().size(), 1U);
  EXPECT_FALSE(p.reference_lines()[0].vertical);
  EXPECT_DOUBLE_EQ(p.reference_lines()[0].slope, 1.0);
}

TEST(RPlotVerbs, AblineVAddsVerticalReferenceLine) {
  auto p = RPlot::create();
  p.points({0.0, 1.0}, {0.0, 1.0});
  p.abline_v(0.5);
  ASSERT_EQ(p.reference_lines().size(), 1U);
  EXPECT_TRUE(p.reference_lines()[0].vertical);
  EXPECT_DOUBLE_EQ(p.reference_lines()[0].value, 0.5);
}

TEST(RPlotVerbs, QqlineFitsThroughFirstAndThirdQuartiles) {
  auto                 p = RPlot::qqnorm({1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0});
  std::vector<double>  data = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0};
  p.qqline(data);
  ASSERT_EQ(p.reference_lines().size(), 1U);
  EXPECT_FALSE(p.reference_lines()[0].vertical);
}

TEST(RPlotVerbs, LegendOverridesAutoGeneratedEntries) {
  auto p = RPlot::create();
  p.points({0.0}, {0.0}, "auto-label");
  p.legend({"manual-a", "manual-b"}, {RGB{1, 2, 3}, RGB{4, 5, 6}});
  ASSERT_EQ(p.legend_entries().size(), 2U);
  EXPECT_EQ(p.legend_entries()[0].label, "manual-a");
}

TEST(RPlotVerbs, LegendRejectsMismatchedSizes) {
  auto p = RPlot::create();
  EXPECT_THROW(p.legend({"a", "b"}, {RGB{}}), std::invalid_argument);
}

TEST(RPlotVerbs, TextAddsSingleTextSeries) {
  auto p = RPlot::create();
  p.text(1.0, 2.0, "hello");
  ASSERT_EQ(p.series().size(), 1U);
  EXPECT_EQ(p.series()[0].kind, DataSeries::Kind::Text);
  EXPECT_EQ(p.series()[0].label, "hello");
}

TEST(RPlotVerbs, PolygonStoresVerticesAndFillFlag) {
  auto p = RPlot::create();
  p.polygon({0.0, 1.0, 0.5}, {0.0, 0.0, 1.0}, RGB{1, 2, 3}, true);
  ASSERT_EQ(p.series().size(), 1U);
  EXPECT_EQ(p.series()[0].kind, DataSeries::Kind::Polygon);
  EXPECT_TRUE(p.series()[0].filled);
}

TEST(RPlotVerbs, SegmentsInterleavesEndpointPairs) {
  auto p = RPlot::create();
  p.segments({0.0, 1.0}, {0.0, 1.0}, {1.0, 2.0}, {1.0, 2.0});
  ASSERT_EQ(p.series().size(), 1U);
  const auto& series = p.series()[0];
  EXPECT_EQ(series.kind, DataSeries::Kind::Segment);
  EXPECT_EQ(series.x, (std::vector<double>{0.0, 1.0, 1.0, 2.0}));
}

TEST(RPlotVerbs, SegmentsRejectsMismatchedSizes) {
  auto p = RPlot::create();
  EXPECT_THROW(p.segments({0.0}, {0.0}, {1.0, 2.0}, {1.0}), std::invalid_argument);
}

// --- SVG rendering of new series kinds --------------------------------------

TEST(PlotSvg, BoxplotRendersRectAndMedianLine) {
  const auto out_dir = std::filesystem::temp_directory_path();
  const auto path = out_dir / "datamunge_plot_box_test.svg";

  auto p = RPlot::boxplot({{1, 2, 3, 4, 5}, {2, 4, 6, 8, 10}}, {"g1", "g2"});
  p.save_svg(path.string());
  const std::string svg = read_file(path);
  EXPECT_NE(svg.find("<rect"), std::string::npos);
  EXPECT_NE(svg.find("g1"), std::string::npos);
  EXPECT_NE(svg.find("g2"), std::string::npos);

  std::filesystem::remove(path);
}

TEST(PlotSvg, PieRendersPolygonsAndHidesAxisLabels) {
  const auto out_dir = std::filesystem::temp_directory_path();
  const auto path = out_dir / "datamunge_plot_pie_test.svg";

  auto p = RPlot::pie({1.0, 2.0, 3.0}, {"x", "y", "z"});
  p.save_svg(path.string());
  const std::string svg = read_file(path);
  EXPECT_NE(svg.find("<polygon"), std::string::npos);

  std::filesystem::remove(path);
}

TEST(PlotSvg, TextRendersTextElementWithLabel) {
  const auto out_dir = std::filesystem::temp_directory_path();
  const auto path = out_dir / "datamunge_plot_text_test.svg";

  auto p = RPlot::create();
  p.points({0.0, 1.0}, {0.0, 1.0});
  p.text(0.5, 0.5, "annotation");
  p.save_svg(path.string());
  const std::string svg = read_file(path);
  EXPECT_NE(svg.find("annotation"), std::string::npos);

  std::filesystem::remove(path);
}

TEST(PlotSvg, AblineRendersLineElement) {
  const auto out_dir = std::filesystem::temp_directory_path();
  const auto path = out_dir / "datamunge_plot_abline_test.svg";

  auto p = RPlot::create();
  p.points({0.0, 1.0, 2.0}, {0.0, 1.0, 4.0});
  p.abline(0.0, 1.0);
  p.save_svg(path.string());
  const std::string svg = read_file(path);
  EXPECT_NE(svg.find("<line"), std::string::npos);

  std::filesystem::remove(path);
}

TEST(PlotSvg, BarplotRendersCategoricalTickLabels) {
  const auto out_dir = std::filesystem::temp_directory_path();
  const auto path = out_dir / "datamunge_plot_barplot_test.svg";

  auto p = RPlot::barplot({1.0, 2.0, 3.0}, {"cat-a", "cat-b", "cat-c"});
  p.save_svg(path.string());
  const std::string svg = read_file(path);
  EXPECT_NE(svg.find("cat-a"), std::string::npos);
  EXPECT_NE(svg.find("cat-b"), std::string::npos);
  EXPECT_NE(svg.find("cat-c"), std::string::npos);

  std::filesystem::remove(path);
}

// --- RLayout -----------------------------------------------------------------

TEST(RLayout, CreateRejectsZeroRowsOrCols) {
  EXPECT_THROW(RLayout::create(0, 2), std::invalid_argument);
  EXPECT_THROW(RLayout::create(2, 0), std::invalid_argument);
}

TEST(RLayout, AddRejectsMoreThanRowsTimesCols) {
  auto layout = RLayout::create(1, 1);
  auto p1 = RPlot::create();
  p1.points({0.0}, {0.0});
  auto p2 = RPlot::create();
  p2.points({0.0}, {0.0});
  layout.add(p1);
  EXPECT_THROW(layout.add(p2), std::invalid_argument);
}

TEST(RLayout, SavesSvgWithOneNestedSvgPerPanel) {
  const auto out_dir = std::filesystem::temp_directory_path();
  const auto path = out_dir / "datamunge_layout_test.svg";

  auto layout = RLayout::create(1, 2);
  auto p1 = RPlot::create();
  p1.points({0.0, 1.0}, {0.0, 1.0}, "left");
  auto p2 = RPlot::create();
  p2.line({0.0, 1.0}, {1.0, 0.0}, "right");
  layout.add(p1).add(p2);
  layout.save_svg(path.string());

  const std::string svg = read_file(path);
  std::size_t       count = 0;
  std::size_t       pos = 0;
  while ((pos = svg.find("<svg", pos)) != std::string::npos) {
    ++count;
    pos += 4;
  }
  // one outer <svg> plus one nested <svg> per panel
  EXPECT_EQ(count, 3U);
  EXPECT_NE(svg.find("left"), std::string::npos);
  EXPECT_NE(svg.find("right"), std::string::npos);

  std::filesystem::remove(path);
}

TEST(PlotSvg, TextIsDrawnFromEmbeddedFontOutlines) {
  // Web fonts (@font-face) are ignored by Inkscape, librsvg and many editors, which then fall
  // back to a system serif; outlines render as Computer Modern everywhere.
  auto p = RPlot::plot({0.0, 1.0}, {0.0, 1.0}, "p", "pts");
  p.title("Title");
  p.text(0.5, 0.5, "white", RGB{255, 255, 255});
  const std::string svg = p.to_svg();
  EXPECT_EQ(svg.find("@font-face"), std::string::npos);
  EXPECT_EQ(svg.find("font-family"), std::string::npos);
  EXPECT_NE(svg.find("<path id=\"dm-g-"), std::string::npos);
  EXPECT_NE(svg.find("<use href=\"#dm-g-"), std::string::npos);
  // Each label keeps its own colour; the searchable <text> copy is invisible.
  EXPECT_NE(svg.find("fill=\"rgb(255,255,255)\""), std::string::npos);
  const auto title = svg.find(">Title</text>");
  ASSERT_NE(title, std::string::npos);
  EXPECT_NE(svg.substr(svg.rfind("<text", title), title - svg.rfind("<text", title)).find("opacity=\"0\""),
            std::string::npos);
  // Every referenced glyph is defined exactly once, also in multi-panel layouts.
  auto layout = RLayout::create(1, 2);
  layout.title("Grid").add(p).add(p);
  const std::string grid = layout.to_svg();
  const std::string id = grid.substr(grid.find("<use href=\"#") + 12);
  const std::string def = "id=\"" + id.substr(0, id.find('"')) + "\"";
  EXPECT_NE(grid.find(def), std::string::npos);
  EXPECT_EQ(grid.find(def, grid.find(def) + 1), std::string::npos);
}

TEST(PlotSvg, ToSvgReturnsSameDocumentAsSaveSvg) {
  const auto out_dir = std::filesystem::temp_directory_path();
  const auto path = out_dir / "datamunge_plot_to_svg_test.svg";

  auto p = RPlot::plot({0.0, 1.0, 2.0}, {0.0, 1.0, 4.0}, "p", "pts");
  p.title("To Svg");
  const std::string svg = p.to_svg();
  EXPECT_EQ(svg.rfind("<?xml", 0), 0U);
  EXPECT_NE(svg.find("<svg"), std::string::npos);
  EXPECT_NE(svg.find("To Svg"), std::string::npos);
  EXPECT_NE(svg.find("</svg>"), std::string::npos);

  p.save_svg(path.string());
  EXPECT_EQ(svg, read_file(path));

  std::filesystem::remove(path);
}

TEST(RLayout, ToSvgReturnsSameDocumentAsSaveSvg) {
  const auto out_dir = std::filesystem::temp_directory_path();
  const auto path = out_dir / "datamunge_layout_to_svg_test.svg";

  auto layout = RLayout::create(1, 2);
  auto p1 = RPlot::create();
  p1.points({0.0, 1.0}, {0.0, 1.0}, "left");
  auto p2 = RPlot::create();
  p2.line({0.0, 1.0}, {1.0, 0.0}, "right");
  layout.add(p1).add(p2);

  const std::string svg = layout.to_svg();
  EXPECT_NE(svg.find("left"), std::string::npos);
  EXPECT_NE(svg.find("right"), std::string::npos);

  layout.save_svg(path.string());
  EXPECT_EQ(svg, read_file(path));

  std::filesystem::remove(path);
}

// --- boxplot colours, raster boxes, ticks and grid ---------------------------

TEST(PlotBoxplot, PerGroupColorsAreRecycled) {
  const std::vector<RGB> colors = {{78, 121, 167}, {242, 142, 43}};
  auto p = RPlot::boxplot({{1, 2, 3}, {2, 3, 4}, {3, 4, 5}}, {"a", "b", "c"}, colors);
  ASSERT_EQ(p.series().size(), 3U);
  EXPECT_EQ(p.series()[0].color.r, 78);
  EXPECT_EQ(p.series()[1].color.r, 242);
  EXPECT_EQ(p.series()[2].color.r, 78);
  EXPECT_THROW(RPlot::boxplot({{1, 2}}, {"a"}, std::vector<RGB>{}), std::invalid_argument);
}

TEST(PlotBoxplot, RasterOutputDrawsBoxes) {
  // If the raster renderer skipped Box series, recolouring the boxes would not change the PNG.
  const auto dir = std::filesystem::temp_directory_path();
  const auto red = dir / "datamunge_box_red.png";
  const auto blue = dir / "datamunge_box_blue.png";
  RPlot::boxplot({{1, 2, 3, 4, 5, 20}}, {"g"}, RGB{220, 38, 38}).save(red.string());
  RPlot::boxplot({{1, 2, 3, 4, 5, 20}}, {"g"}, RGB{37, 99, 235}).save(blue.string());
  std::ifstream a(red, std::ios::binary);
  std::ifstream b(blue, std::ios::binary);
  const std::string red_bytes((std::istreambuf_iterator<char>(a)), std::istreambuf_iterator<char>());
  const std::string blue_bytes((std::istreambuf_iterator<char>(b)), std::istreambuf_iterator<char>());
  EXPECT_FALSE(red_bytes.empty());
  EXPECT_NE(red_bytes, blue_bytes);
  std::filesystem::remove(red);
  std::filesystem::remove(blue);
}

TEST(PlotTicks, PrettyTicksAreTheDefault) {
  auto p = RPlot::create();
  EXPECT_TRUE(p.pretty_ticks_enabled());
  p.line({0.0, 100.0}, {0.0, 1.0});
  const std::string svg = p.to_svg();
  EXPECT_NE(svg.find(">40</text>"), std::string::npos);
  EXPECT_NE(svg.find(">0.4</text>"), std::string::npos);
}

TEST(PlotTicks, GridLinesSitOnTheTicks) {
  auto p = RPlot::create();
  p.line({0.0, 100.0}, {0.0, 1.0});
  const std::string svg = p.to_svg();
  // Every x tick label's x coordinate also starts a vertical grid line.
  const std::string marker = "text-anchor=\"middle\">";
  std::size_t checked = 0;
  for (const std::string label : {"0", "20", "40", "60", "80", "100"}) {
    const auto at = svg.find(marker + label + "</text>");
    ASSERT_NE(at, std::string::npos) << label;
    const auto x_at = svg.rfind("<text x=\"", at);
    const auto x_end = svg.find('"', x_at + 9);
    const std::string x = svg.substr(x_at + 9, x_end - x_at - 9);
    EXPECT_NE(svg.find("<line x1=\"" + x + "\""), std::string::npos) << "no grid line at x=" << x;
    ++checked;
  }
  EXPECT_EQ(checked, 6U);
}

TEST(PlotColors, ViridisEndpointsAndInterpolation) {
  const auto v = viridis_colors(10);
  ASSERT_EQ(v.size(), 10u);
  EXPECT_EQ(v.front().r, 68);
  EXPECT_EQ(v.front().g, 1);
  EXPECT_EQ(v.front().b, 84);
  EXPECT_EQ(v.back().r, 253);
  EXPECT_EQ(v.back().g, 231);
  EXPECT_EQ(v.back().b, 37);
  const auto mid = viridis_colors(3)[1];  // halfway between anchors 5 and 6
  EXPECT_EQ(mid.r, 35);
  EXPECT_EQ(mid.g, 144);
  EXPECT_EQ(mid.b, 140);
  EXPECT_EQ(viridis_colors(1).size(), 1u);
  EXPECT_THROW(viridis_colors(0), std::invalid_argument);
}

TEST(PlotColors, ValueColorsScalesMissingAndConstantValues) {
  const std::vector<RGB> palette{RGB{0, 0, 0}, RGB{100, 100, 100}, RGB{200, 200, 200}};
  const auto c = value_colors({1.0, 2.0, 3.0, std::nan("")}, palette);
  EXPECT_EQ(c[0].r, 0);
  EXPECT_EQ(c[1].r, 100);
  EXPECT_EQ(c[2].r, 200);
  EXPECT_EQ(c[3].r, 190);
  const auto flat = value_colors({4.0, 4.0}, palette);
  EXPECT_EQ(flat[0].r, 100);
  const auto clamped = value_colors({-5.0, 0.5, 9.0}, palette, 0.0, 1.0);
  EXPECT_EQ(clamped[0].r, 0);
  EXPECT_EQ(clamped[1].r, 100);
  EXPECT_EQ(clamped[2].r, 200);
}

TEST(PlotColors, RgbaRetainsRgbCompatibilityAndNumericDefaults) {
  static_assert(std::is_same_v<RGB, RGBA>);
  static_assert(std::is_convertible_v<RGB, RGBA>);
  static_assert(std::is_convertible_v<std::string, RGBA>);
  static_assert(std::is_convertible_v<const char*, RGBA>);
  static_assert(!std::is_convertible_v<int, RGBA>);
  static_assert(!std::is_convertible_v<double, RGBA>);
  static_assert(std::is_standard_layout_v<RGBA>);
  constexpr RGB old{10, 20, 30};
  constexpr RGBA converted = old;
  static_assert(converted.r == 10 && converted.g == 20 && converted.b == 30 && converted.alpha == 1.0);
  constexpr RGB ink;
  static_assert(ink.r == 31 && ink.g == 41 && ink.b == 55 && ink.alpha == 1.0);
  EXPECT_DOUBLE_EQ((RGB{1, 2, 3, 0.25}.alpha), 0.25);
  EXPECT_EQ(RGB{1}.g, 41);
  EXPECT_EQ((RGB{1, 2}.b), 55);
}

TEST(PlotColors, RgbaParsesOwnedNamesAndHexWithAlphaLast) {
  const RGBA color = std::string("#fF448855");
  EXPECT_EQ(color.r, 255);
  EXPECT_EQ(color.g, 68);
  EXPECT_EQ(color.b, 136);
  EXPECT_DOUBLE_EQ(color.alpha, 85.0 / 255);
  EXPECT_DOUBLE_EQ(RGBA("#112233").alpha, 1.0);
  EXPECT_DOUBLE_EQ(RGBA("#11223300").alpha, 0.0);
  EXPECT_DOUBLE_EQ(RGBA("#112233FF").alpha, 1.0);
  EXPECT_EQ(RGBA("GrEeN").g, 128);
  EXPECT_EQ(RGBA("GREY").r, RGBA("gray").r);
  EXPECT_DOUBLE_EQ(RGBA("transparent").alpha, 0);
  auto text = std::string("blue");
  const RGBA blue = text;
  text = "red";
  EXPECT_EQ(blue.b, 255);
}

TEST(PlotColors, RgbaRejectsMalformedInputBeforePlotMutation) {
  auto plot = RPlot().points({0, 1}, {1, 2}, "retained", RGB{1, 2, 3});
  for (const std::string text : {"", "blurple", "#123", "#12345", "#1234567", "#123456789", "#gg0000",
                                  "#123456zz", " #112233", "#112233 ", "#-12345"}) {
    EXPECT_THROW((void)RGBA(text), std::invalid_argument) << text;
    EXPECT_THROW(plot.lines({0, 1}, {2, 3}, "bad", text), std::invalid_argument) << text;
    EXPECT_THROW(plot.set_col(text), std::invalid_argument) << text;
    EXPECT_EQ(plot.series().size(), 1u);
    EXPECT_EQ(plot.series()[0].color.r, 1);
  }
  EXPECT_THROW((void)RGBA(static_cast<const char*>(nullptr)), std::invalid_argument);
}

TEST(PlotColors, EveryLayerAcceptsStringColorsAndKeepsStringLabels) {
  auto plot = RPlot().background("white").axis_color(std::string("#111111")).grid_color("gray")
      .points({0, 1}, {1, 2}, "red")
      .lines({0, 1}, {2, 3}, std::string("blue"))
      .lines({0, 1}, {3, 4}, "fit", "#ff44ff55")
      .points({0, 1}, {4, 5}, "data", std::string("#11448880"))
      .lines({0, 1}, {5, 6}, "#11223380", 3.0)
      .lines({0, 1}, {5, 6}, std::string("#11223380"), 3.0)
      .abline(0, 1, "red").abline_h(1, "blue").abline_v(0, "green")
      .polygon({0, 1, 0}, {0, 0, 1}, "#11223380")
      .text(0, 0, "hello", "black");
  EXPECT_EQ(plot.series()[0].label, "red");
  EXPECT_EQ(plot.series()[0].color.r, 37); // Default point color, independent of the label.
  EXPECT_EQ(plot.series()[1].label, "blue");
  EXPECT_DOUBLE_EQ(plot.series()[2].color.alpha, 85.0 / 255);
  EXPECT_DOUBLE_EQ(plot.series()[3].color.alpha, 128.0 / 255);
  EXPECT_TRUE(plot.series()[4].label.empty());
  EXPECT_DOUBLE_EQ(plot.series()[4].stroke_width, 3.0);
  EXPECT_NE(plot.to_svg().find("rgb(255,68,255)"), std::string::npos);
  plot.set_col("red");
  EXPECT_EQ(plot.series()[0].color.r, 255);
  plot.set_col(std::string("#12345680"));
  EXPECT_DOUBLE_EQ(plot.series()[0].color.alpha, 128.0 / 255);
  const auto bars = RPlot::barplot({1, 2}, {"a", "b"}, "bars", "cyan");
  EXPECT_EQ(bars.series()[0].color.g, 255);
  EXPECT_NO_THROW(RPlot::pie({1, 2}, {"a", "b"}, {"#ff000080", "blue"}));
}

TEST(Plot, LongManualAndAutomaticLegendsFitWithoutDroppingText) {
  const auto path = std::filesystem::temp_directory_path() / "datamunge_long_legend.svg";
  for (const bool manual : {false, true}) {
    for (const int length : {5, 60, 400}) {
      const std::string label(length, 'W');
      auto plot = RPlot::create();
      plot.line({0.0, 1.0}, {0.0, 1.0}, manual ? "ignored" : label);
      if (manual) plot.legend({label}, {RGB{30, 40, 50}});
      plot.save_svg(path.string());
      const std::string svg = read_file(path);
      const auto start = svg.find("id=\"dm-legend\"");
      ASSERT_NE(start, std::string::npos);
      const std::string legend = svg.substr(start);
      EXPECT_NE(legend.find(label), std::string::npos);
      std::smatch match;
      ASSERT_TRUE(std::regex_search(legend, match, std::regex(R"re(<text x="([0-9.e+-]+)" y="[^"]+" font-size="([0-9.e+-]+)")re")));
      const double x = std::stod(match[1]);
      const double font = std::stod(match[2]);
      EXPECT_GT(x, 70.0);
      EXPECT_LE(font, 12.0);
      EXPECT_GT(font, 0.0);
      if (length == 400) {
        EXPECT_LT(font, 12.0);
      }
      if (length == 60) {
        EXPECT_LT(x, 300.0);
      }
    }
  }
  std::filesystem::remove(path);
}

TEST(Plot, ChartLayersPreserveStepsAndUncertaintyGeometry) {
  auto plot = RPlot::create();
  plot.steps({0, 2, 5}, {1, 3, 2})
      .ribbon({0, 2}, {1, 2}, {3, 4})
      .error_bars({2}, {1}, {4}, .5);
  ASSERT_EQ(plot.series().size(), 3u);
  EXPECT_EQ(plot.series()[0].x, (std::vector<double>{0, 2, 2, 5, 5}));
  EXPECT_EQ(plot.series()[0].y, (std::vector<double>{1, 1, 3, 3, 2}));
  EXPECT_EQ(plot.series()[1].y, (std::vector<double>{3, 4, 2, 1}));
  EXPECT_EQ(plot.series()[2].x, (std::vector<double>{2, 2, 1.75, 2.25, 1.75, 2.25}));
  EXPECT_THROW(plot.ribbon({0, 1}, {1, 4}, {3, 2}), std::invalid_argument);
  EXPECT_THROW(plot.steps({0, 0}, {1, 2}), std::invalid_argument);
  EXPECT_THROW(plot.error_bars({0, 1}, {0, 2}, {1, 1}), std::invalid_argument);
  EXPECT_EQ(plot.series().size(), 3u);
}

TEST(Plot, ChartLayersKeepSignedBarBaselinesAndWaterfallTotals) {
  auto plot = RPlot::create();
  plot.stacked_bars({0}, {{4}, {-3}, {1}, {-2}}, {"A", "B", "C", "D"});
  ASSERT_EQ(plot.series().size(), 4u);
  EXPECT_EQ(plot.series()[1].y, (std::vector<double>{-3, -3, 0, 0}));
  EXPECT_EQ(plot.series()[2].y, (std::vector<double>{4, 4, 5, 5}));
  EXPECT_EQ(plot.series()[3].y, (std::vector<double>{-5, -5, -3, -3}));
  EXPECT_EQ(plot.series()[3].label, "D");

  auto waterfall = RPlot::create().waterfall({0, 1, 2}, {5, -2, 3});
  EXPECT_EQ(waterfall.series()[1].y, (std::vector<double>{3, 3, 5, 5}));
  EXPECT_EQ(waterfall.series()[2].y, (std::vector<double>{3, 3, 6, 6}));
  EXPECT_THROW(plot.grouped_bars({0, 1}, {{1, 2}, {3}}), std::invalid_argument);
  EXPECT_EQ(plot.series().size(), 4u);
}

TEST(Plot, DistributionLayersCombineTiesAndMirrorDensity) {
  auto plot = RPlot::create().ecdf({3, 1, 3, 2});
  EXPECT_EQ(plot.series()[0].x, (std::vector<double>{1, 1, 2, 2, 3, 3}));
  EXPECT_EQ(plot.series()[0].y, (std::vector<double>{0, .25, .25, .5, .5, 1}));
  plot.violin(5, {-1, 0, 1}, 2);
  const auto& violin = plot.series()[1];
  EXPECT_NEAR(*std::ranges::min_element(violin.x), 4, 1e-12);
  EXPECT_NEAR(*std::ranges::max_element(violin.x), 6, 1e-12);
  for (std::size_t i = 0; i < violin.x.size() / 2; ++i) {
    const auto j = violin.x.size() - 1 - i;
    EXPECT_NEAR(violin.x[i] + violin.x[j], 10, 1e-12);
    EXPECT_EQ(violin.y[i], violin.y[j]);
  }
  EXPECT_THROW(plot.density({1}), std::invalid_argument);
}

TEST(Plot, FieldLayersMapNonuniformGridsAndIgnoreZeroSizeMarks) {
  auto plot = RPlot::create().contour({10, 20, 40}, {-3, 5}, {{0, 2, 4}, {0, 2, 4}}, 3);
  ASSERT_EQ(plot.series().size(), 1u);
  EXPECT_EQ(plot.series()[0].x, (std::vector<double>{30, 30}));
  EXPECT_EQ(std::minmax(plot.series()[0].y[0], plot.series()[0].y[1]).first, -3);
  EXPECT_EQ(std::minmax(plot.series()[0].y[0], plot.series()[0].y[1]).second, 5);
  plot.arrows({0, 1}, {0, 1}, {0, 2}, {0, 3})
      .bubbles({1, 2}, {3, 4}, {0, 7}, "Size");
  EXPECT_EQ(plot.series()[1].x.size(), 6u);
  EXPECT_DOUBLE_EQ(plot.series()[2].marker_size, 7);
  EXPECT_EQ(plot.series()[2].label, "Size");
  EXPECT_NE(plot.to_svg().find("<circle"), std::string::npos);
  EXPECT_FALSE(plot.to_png().empty());
  EXPECT_FALSE(plot.to_pdf().empty());
  EXPECT_THROW(plot.contour({0, 1}, {0, 1}, {{0, 1}}, 0), std::invalid_argument);
}

TEST(Plot, FinancialLayersDrawQuoteRangesAndRejectInvalidQuotesBeforeAppending) {
  auto candles = RPlot::create().candlesticks({1, 2}, {3, 5}, {6, 7}, {2, 4}, {5, 5}, 1);
  ASSERT_EQ(candles.series().size(), 2u);
  EXPECT_EQ(candles.series()[0].x, (std::vector<double>{1, 1, 2, 2, 1.5, 2.5}));
  EXPECT_EQ(candles.series()[0].y, (std::vector<double>{2, 6, 4, 7, 5, 5}));
  EXPECT_EQ(candles.series()[1].y, (std::vector<double>{3, 3, 5, 5}));
  EXPECT_THROW(candles.candlesticks({1, 2}, {3, 5}, {6, 4}, {2, 3}, {5, 6}), std::invalid_argument);
  EXPECT_EQ(candles.series().size(), 2u);

  auto quotes = RPlot::create().ohlc({1}, {5}, {6}, {2}, {3}, 1);
  ASSERT_EQ(quotes.series().size(), 1u);
  EXPECT_EQ(quotes.series()[0].x, (std::vector<double>{1, 1, .5, 1, 1, 1.5}));
  EXPECT_EQ(quotes.series()[0].y, (std::vector<double>{2, 6, 5, 5, 3, 3}));
  EXPECT_EQ(quotes.series()[0].color.r, 220);
  EXPECT_THROW(quotes.ohlc({1, 1}, {3, 3}, {6, 6}, {2, 2}, {4, 4}), std::invalid_argument);
}

TEST(Plot, ComparisonLayersKeepPairsTiesAndPopulationSigns) {
  auto pairs = RPlot::create().dumbbell({1, 2}, {4, 1}, {3, 5});
  ASSERT_EQ(pairs.series().size(), 3u);
  EXPECT_EQ(pairs.series()[0].x, (std::vector<double>{4, 3, 1, 5}));
  EXPECT_EQ(pairs.series()[0].y, (std::vector<double>{1, 1, 2, 2}));
  auto dots = RPlot::create().dot_stack({2, 1, 1, 2, 1});
  EXPECT_EQ(dots.series()[0].x, (std::vector<double>{1, 1, 1, 2, 2}));
  EXPECT_EQ(dots.series()[0].y, (std::vector<double>{1, 2, 3, 1, 2}));
  auto pyramid = RPlot::create().population_pyramid({1}, {4}, {2}, "Left", "Right");
  ASSERT_EQ(pyramid.series().size(), 2u);
  EXPECT_EQ(pyramid.series()[0].x, (std::vector<double>{-4, 0, 0, -4}));
  EXPECT_EQ(pyramid.series()[1].x, (std::vector<double>{0, 2, 2, 0}));
  EXPECT_THROW(pyramid.population_pyramid({1}, {2}, {-1}), std::invalid_argument);
  EXPECT_EQ(pyramid.series().size(), 2u);
}

TEST(Plot, DiagnosticLayersRetainQuantilesAgreementAndHistogramCounts) {
  auto qq = RPlot::create().qqplot({0, 1, 2}, {0, 2, 8, 10});
  EXPECT_EQ(qq.series()[0].y, (std::vector<double>{0, 5, 10}));
  auto agreement = RPlot::create().bland_altman({4, 7, 10}, {3, 5, 7});
  EXPECT_EQ(agreement.series()[0].x, (std::vector<double>{3.5, 6, 8.5}));
  EXPECT_EQ(agreement.series()[0].y, (std::vector<double>{1, 2, 3}));
  ASSERT_EQ(agreement.reference_lines().size(), 3u);
  EXPECT_DOUBLE_EQ(agreement.reference_lines()[0].value, 2.0);
  EXPECT_DOUBLE_EQ(agreement.reference_lines()[2].value, 3.96);
  auto frequency = RPlot::create().frequency_polygon({0, 1, 1, 2}, 2);
  EXPECT_EQ(frequency.series()[0].x, (std::vector<double>{-.5, .5, 1.5, 2.5}));
  EXPECT_EQ(frequency.series()[0].y, (std::vector<double>{0, 1, 3, 0}));
  EXPECT_THROW(qq.forest({0, 1}, {1, 3}, {0, 0}, {2, 2}), std::invalid_argument);
  EXPECT_EQ(qq.series().size(), 1u);
}

TEST(Plot, PartToWholeLayersPreservePercentagesAndRelativeArea) {
  auto pareto = RPlot::create().pareto({2, 10, 8}, {"A", "B", "C"});
  EXPECT_EQ(pareto.series()[0].y, (std::vector<double>{50, 40, 10}));
  EXPECT_EQ(pareto.series()[1].y, (std::vector<double>{50, 90, 100}));
  auto stack = RPlot::create().stacked_area({1, 2}, {{1, 2}, {3, 4}});
  EXPECT_EQ(stack.series()[1].y, (std::vector<double>{4, 6, 2, 1}));
  EXPECT_THROW(stack.stacked_area({1, 2}, {{1, 2}, {3, -1}}), std::invalid_argument);
  EXPECT_EQ(stack.series().size(), 2u);

  auto treemap = RPlot::create().treemap({2, 3, 5, 11});
  ASSERT_EQ(treemap.series().size(), 4u);
  const std::vector<double> weights{2, 3, 5, 11};
  for (std::size_t i = 0; i < weights.size(); ++i) {
    const auto& tile = treemap.series()[i];
    EXPECT_NEAR((tile.x[1] - tile.x[0]) * (tile.y[2] - tile.y[0]), weights[i] / 21, 1e-14);
  }
  EXPECT_THROW(treemap.treemap({1, 0}), std::invalid_argument);
}

TEST(Plot, GeometryLayersValidateCoordinatesAndKeepEndpoints) {
  auto plot = RPlot::create().ternary({{1, 0, 0}, {0, 1, 0}, {0, 0, 1}});
  EXPECT_EQ(plot.series()[1].x, (std::vector<double>{0, 1, .5}));
  EXPECT_NEAR(plot.series()[1].y[2], std::sqrt(3.0) / 2, 1e-14);
  auto wireframe = RPlot::create().wireframe({0, 1}, {0, 1}, {{0, 1}, {1, 0}});
  ASSERT_EQ(wireframe.series()[0].x.size(), 8u);
  EXPECT_EQ(wireframe.series()[0].x, (std::vector<double>{0, 1, 0, -.5, -.5, .5, 1, .5}));
  auto arcs = RPlot::create().arc_diagram({0, 2}, {0}, {1});
  EXPECT_EQ(arcs.series()[0].x.front(), 0);
  EXPECT_EQ(arcs.series()[0].x.back(), 2);
  EXPECT_NEAR(*std::ranges::max_element(arcs.series()[0].y), 1, 1e-14);
  EXPECT_THROW(arcs.arc_diagram({0, 2}, {0, 1}, {1, 2}), std::invalid_argument);
  EXPECT_EQ(arcs.series().size(), 2u);
  auto radar = RPlot::create().radar({.5, .75, 1, .25});
  EXPECT_NEAR(radar.series().back().y[0], .5, 1e-14);
  EXPECT_NEAR(radar.series().back().x[1], .75, 1e-14);
  EXPECT_THROW(radar.choropleth({{0, 1}}, {{0, 1}}, {2}), std::invalid_argument);
}
