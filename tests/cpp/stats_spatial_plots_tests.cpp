/// @file stats_spatial_plots_tests.cpp
/// @brief Checks spatial and point-pattern figures against the statistics they draw.

#include <datamunge/stats/spatial_plots.hpp>

#include <gtest/gtest.h>

#include <cmath>
#include <format>
#include <numbers>
#include <string>

namespace s = datamunge::stats;
namespace g = datamunge::graphics;
using Kind = g::DataSeries::Kind;
using Matrix = datamunge::linalg::DenseMatrix<double>;

namespace {

template <class P>
const g::DataSeries& find(const P& p, Kind kind, const std::string& label) {
  for (const auto& d : p.series())
    if (d.kind == kind && d.label == label) return d;
  throw std::runtime_error("series not found: " + label);
}

Matrix lattice(std::size_t side) {
  std::vector<double> x;
  for (std::size_t i = 0; i < side; ++i) x.push_back(static_cast<double>(i));
  return s::grid_coordinates(x, x);
}

} // namespace

TEST(SpatialPlots, VariogramPointsAndModels) {
  const auto xy = lattice(6);
  std::vector<double> z;
  for (std::size_t i = 0; i < xy.rows(); ++i) z.push_back(std::sin(xy(i, 0)) + 0.3 * xy(i, 1));
  const auto bins = s::empirical_variogram(xy, z, {.boundaries = {0, 1.5, 3, 4.5}});
  const s::VariogramModel m{.kind = s::VariogramModelKind::exponential, .nugget = 0.1, .partial_sill = 1, .range = 2};
  const auto p = s::plot_variogram(bins, {m});
  const auto& pts = find(p, Kind::Scatter, "empirical");
  ASSERT_EQ(pts.x.size(), bins.size());
  for (std::size_t k = 0; k < bins.size(); ++k) EXPECT_DOUBLE_EQ(pts.y[k], bins[k].gamma);
  const auto& line = find(p, Kind::Line, "model");
  for (std::size_t k = 1; k < line.x.size(); k += 50) EXPECT_NEAR(line.y[k], s::variogram_model_value(m, line.x[k]), 1e-12);
  // Directional bins get one series per direction; models must match their number.
  const auto dir = s::empirical_variogram(xy, z, {.boundaries = {0, 1.5, 3}, .directions = {0, 90}});
  const auto pd = s::plot_variogram(dir, {m, m});
  EXPECT_NO_THROW((void)find(pd, Kind::Scatter, "azimuth 0°"));
  EXPECT_NO_THROW((void)find(pd, Kind::Scatter, "azimuth 90°"));
  EXPECT_THROW((void)s::plot_variogram(dir, {m, m, m}), std::invalid_argument);
  EXPECT_THROW((void)s::plot_variogram({}, {}), std::invalid_argument);
}

TEST(SpatialPlots, KrigingMapsMatchPredictions) {
  const Matrix xy(4, 2, std::vector<double>{0, 0, 2, 0, 0, 2, 2, 2});
  const std::vector<double> z{1, 2, 3, 5};
  const std::vector<double> gx{0, 1, 2}, gy{0, 1, 2};
  const s::VariogramModel m{.kind = s::VariogramModelKind::exponential, .partial_sill = 1, .range = 1};
  const auto k = s::ordinary_kriging(xy, z, s::grid_coordinates(gx, gy), m);
  const auto layout = s::plot_kriging(xy, z, gx, gy, k);
  ASSERT_EQ(layout.panel_count(), 2u);
  // Without a nugget, kriging interpolates: the prediction at (2, 2) is 5 and its SE is 0.
  EXPECT_NEAR(k.prediction[2 * 3 + 2], 5, 1e-9);
  EXPECT_NEAR(k.variance[2 * 3 + 2], 0, 1e-9);
  // Sample points are drawn on both panels.
  for (std::size_t p = 0; p < 2; ++p) {
    bool found = false;
    for (const auto& d : layout.panel(p).series())
      if (d.kind == Kind::Scatter && d.x.size() == 4 && d.y[3] == 2) found = true;
    EXPECT_TRUE(found);
  }
  EXPECT_THROW((void)s::plot_kriging(xy, z, {0, 1}, gy, k), std::invalid_argument);
  const auto g = s::grid_coordinates(gx, gy);
  EXPECT_DOUBLE_EQ(g(5, 0), 1);
  EXPECT_DOUBLE_EQ(g(5, 1), 2);
}

TEST(SpatialPlots, MoranScatterSlopeIsMoransIAndLisaColours) {
  const auto xy = lattice(5);
  std::vector<double> v;
  for (std::size_t i = 0; i < xy.rows(); ++i) v.push_back(xy(i, 0) + 0.5 * std::sin(3.0 * i));
  const auto rook = s::distance_band_weights(xy, 0, 1.0);
  const auto p = s::plot_moran_scatter(v, rook);
  const double moran = s::morans_i(v, s::row_standardize(rook)).statistic;
  const g::DataSeries* line = nullptr;
  for (const auto& d : p.series())
    if (d.kind == Kind::Line) line = &d;
  ASSERT_NE(line, nullptr);
  EXPECT_NEAR((line->y[1] - line->y[0]) / (line->x[1] - line->x[0]), moran, 1e-12);
  // The LISA map colours exactly the significant locations.
  const s::LocalStatisticOptions o{};
  const auto local = s::local_morans_i(v, rook, o);
  const auto layout = s::plot_lisa(xy, v, rook, o, 0.05, 1);
  std::size_t significant = 0, coloured = 0;
  for (const auto& l : local) significant += l.p_value < 0.05;
  for (const auto& d : layout.panel(1).series())
    if (d.kind == Kind::Polygon && !(d.color.r == 229 && d.color.g == 231 && d.color.b == 235)) ++coloured;
  EXPECT_EQ(coloured, significant);
  EXPECT_GT(significant, 0u);
  EXPECT_THROW((void)s::plot_lisa(xy, v, rook, o, 1.5), std::invalid_argument);
  EXPECT_THROW((void)s::plot_moran_scatter(std::vector<double>(25, 1.0), rook), std::invalid_argument);
}

TEST(SpatialPlots, PointPatternFunctionsAndEnvelopes) {
  // G and F by hand: three points, unit window.
  const Matrix p(3, 2, std::vector<double>{0.4, 0.5, 0.5, 0.5, 0.5, 0.9});
  const auto gv = s::nearest_neighbour_g(p, {}, {0.05, 0.2, 0.45});
  EXPECT_DOUBLE_EQ(gv[0], 0.0);
  EXPECT_DOUBLE_EQ(gv[1], 1.0);   // points 1 and 2 at risk, both with neighbours at 0.1
  EXPECT_DOUBLE_EQ(gv[2], 1.0);   // only point 2 (boundary distance 0.5) at risk
  const auto fv = s::empty_space_f(p, {}, {0.0}, 8);
  EXPECT_DOUBLE_EQ(fv[0], 0.0);
  // Envelopes: CSR values and simulation bounds.
  const auto pts = s::simulate_csr(60, {}, 9);
  const std::vector<double> r{0.02, 0.05, 0.1};
  const auto ek = s::csr_envelope(pts, {}, r, s::PointPatternSummary::k, 19, 2);
  const auto eg = s::csr_envelope(pts, {}, r, s::PointPatternSummary::g, 19, 2);
  for (std::size_t k = 0; k < r.size(); ++k) {
    EXPECT_NEAR(ek.theoretical[k], std::numbers::pi * r[k] * r[k], 1e-15);
    EXPECT_NEAR(eg.theoretical[k], 1 - std::exp(-60 * std::numbers::pi * r[k] * r[k]), 1e-15);
    EXPECT_LE(ek.lower[k], ek.upper[k]);
  }
  EXPECT_EQ(eg.observed, s::nearest_neighbour_g(pts, {}, r));
  // The plot draws the observed functions (L centred by r).
  const auto layout = s::plot_point_pattern_functions(pts, {}, r, 19, 2);
  ASSERT_EQ(layout.panel_count(), 4u);
  const auto& obs = find(layout.panel(0), Kind::Line, "observed");
  EXPECT_EQ(obs.y, ek.observed);
  const auto l = s::besag_l(pts, {}, r);
  const g::DataSeries* lobs = nullptr;
  for (const auto& d : layout.panel(1).series())
    if (d.kind == Kind::Line) lobs = &d;  // observed is drawn last
  ASSERT_NE(lobs, nullptr);
  for (std::size_t k = 0; k < r.size(); ++k) EXPECT_NEAR(lobs->y[k], l[k] - r[k], 1e-12);
  EXPECT_THROW((void)s::csr_envelope(pts, {}, r, s::PointPatternSummary::k, 0), std::invalid_argument);
}

TEST(SpatialPlots, KernelIntensityIntegratesToCount) {
  const auto pts = s::simulate_csr(50, {.xmax = 2}, 4);
  std::vector<double> x, y;
  for (int i = 0; i < 80; ++i) x.push_back((i + 0.5) / 40.0);
  for (int j = 0; j < 40; ++j) y.push_back((j + 0.5) / 40.0);
  const auto z = s::kernel_intensity(pts, {.xmax = 2}, x, y, {.bandwidth = 0.1});
  double total = 0;
  for (const auto& row : z)
    for (double v : row) total += v / 1600.0;
  EXPECT_NEAR(total, 50, 2.5);  // edge correction keeps the mass in the window
  const auto zn = s::kernel_intensity(pts, {.xmax = 2}, x, y, {.bandwidth = 0.1, .edge_correction = false});
  double raw = 0;
  for (const auto& row : zn)
    for (double v : row) raw += v / 1600.0;
  EXPECT_LT(raw, total);
  const auto p = s::plot_intensity(pts, {.xmax = 2}, {.bandwidth = 0.1});
  EXPECT_NE(p.subtitle_text().find("σ = 0.1"), std::string::npos);
  EXPECT_THROW((void)s::kernel_intensity(pts, {.xmax = 2}, x, y, {.bandwidth = -1}), std::invalid_argument);
}

TEST(SpatialPlots, WeightsGraphLinks) {
  // 0-1 mutual, 1-2 one-way, 3 isolated.
  const Matrix xy(4, 2, std::vector<double>{0, 0, 1, 0, 2, 0, 5, 5});
  Matrix w(4, 4);
  w(0, 1) = w(1, 0) = 1, w(2, 1) = 1;
  const auto p = s::plot_weights_graph(xy, w);
  std::vector<const g::DataSeries*> seg;
  for (const auto& d : p.series())
    if (d.kind == Kind::Segment) seg.push_back(&d);
  ASSERT_EQ(seg.size(), 2u);
  EXPECT_EQ(seg[0]->color.r, 107);  // mutual link in grey
  EXPECT_EQ(seg[1]->color.r, 220);  // one-way link in red
  EXPECT_EQ(p.subtitle_text(), "4 locations; 2 links (1 one-way); mean 0.75 neighbours; 1 isolated");
  EXPECT_THROW((void)s::plot_weights_graph(xy, Matrix(3, 3)), std::invalid_argument);
}

TEST(SpatialPlots, ResidualMapColoursAndMoran) {
  const auto xy = lattice(4);
  std::vector<double> r;
  for (std::size_t i = 0; i < xy.rows(); ++i) r.push_back(xy(i, 0) - 1.5 + 0.1 * std::cos(i));
  const auto rook = s::distance_band_weights(xy, 0, 1.0);
  const auto layout = s::plot_spatial_residuals(xy, r, rook, 1);
  ASSERT_EQ(layout.panel_count(), 2u);
  // Diverging scale: the most negative residual is the deepest blue, the most positive red.
  std::size_t lo = 0, hi = 0;
  for (std::size_t i = 1; i < r.size(); ++i) lo = r[i] < r[lo] ? i : lo, hi = r[i] > r[hi] ? i : hi;
  std::vector<const g::DataSeries*> cells;
  for (const auto& d : layout.panel(0).series())
    if (d.kind == Kind::Polygon) cells.push_back(&d);
  ASSERT_GE(cells.size(), r.size());
  EXPECT_GT(cells[lo]->color.b, cells[lo]->color.r);
  EXPECT_GT(cells[hi]->color.r, cells[hi]->color.b);
  const double moran = s::morans_i(r, s::row_standardize(rook)).statistic;
  EXPECT_NE(layout.panel(0).subtitle_text().find(std::format("Moran's I {:.3f}", moran)), std::string::npos);
}
