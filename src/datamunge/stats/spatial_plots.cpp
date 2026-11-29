/// @file spatial_plots.cpp
/// @brief Variograms, kriging maps, Moran and LISA plots, point-pattern envelopes, intensity
/// maps, weights graphs and residual maps.

#include <datamunge/stats/spatial_plots.hpp>

#include "model_plot_helpers.hpp"

#include <datamunge/plot/heatmap.hpp>
#include <datamunge/plot/palette.hpp>

#include <algorithm>
#include <cmath>
#include <format>
#include <limits>
#include <map>
#include <stdexcept>

namespace datamunge::stats {

using graphics::RGBA;
using graphics::RLayout;
using graphics::RPlot;
using namespace plot_detail;

namespace {

RGBA with_alpha(RGBA c, double a) {
  c.alpha = a;
  return c;
}

const char* kind_name(VariogramModelKind k) {
  switch (k) {
  case VariogramModelKind::spherical: return "spherical";
  case VariogramModelKind::exponential: return "exponential";
  case VariogramModelKind::gaussian: return "Gaussian";
  case VariogramModelKind::matern: return "Matérn";
  }
  return "model";
}

void check_coordinates(const linalg::DenseMatrix<double>& xy, std::size_t n, const char* who) {
  if (xy.cols() != 2 || xy.rows() != n || n == 0)
    throw std::invalid_argument(std::string(who) + ": need an n-by-2 coordinate matrix matching the values");
}

void check_weights(const linalg::DenseMatrix<double>& w, std::size_t n, const char* who) {
  if (w.rows() != n || w.cols() != n) throw std::invalid_argument(std::string(who) + ": weights must be n-by-n");
}

/// Coordinate bounds widened by half a cell (or 4% for points).
std::array<double, 4> map_bounds(const linalg::DenseMatrix<double>& xy, double cell) {
  double x0 = xy(0, 0), x1 = x0, y0 = xy(0, 1), y1 = y0;
  for (std::size_t i = 0; i < xy.rows(); ++i)
    x0 = std::min(x0, xy(i, 0)), x1 = std::max(x1, xy(i, 0)), y0 = std::min(y0, xy(i, 1)), y1 = std::max(y1, xy(i, 1));
  const double pad = cell > 0 ? cell / 2 : 0.04 * std::max({x1 - x0, y1 - y0, 1e-9});
  return {x0 - pad, x1 + pad, y0 - pad, y1 + pad};
}

/// Draws each location as a filled square of side cell (or a point when cell is 0).
void draw_cells(RPlot& p, const linalg::DenseMatrix<double>& xy, const std::vector<RGBA>& colors, double cell) {
  if (cell > 0) {
    const double h = cell / 2;
    for (std::size_t i = 0; i < xy.rows(); ++i) {
      const double x = xy(i, 0), y = xy(i, 1);
      p.polygon({x - h, x + h, x + h, x - h}, {y - h, y - h, y + h, y + h}, colors[i], true);
    }
  } else {
    std::vector<double> x(xy.rows()), y(xy.rows());
    for (std::size_t i = 0; i < xy.rows(); ++i) x[i] = xy(i, 0), y[i] = xy(i, 1);
    p.points_colored(x, y, colors, 7);
  }
}

void finish_map(RPlot& p, const linalg::DenseMatrix<double>& xy, double cell, double extra_right = 0) {
  const auto b = map_bounds(xy, cell);
  p.x_limits(b[0], b[1] + extra_right * (b[1] - b[0])).y_limits(b[2], b[3]).aspect(1).x_label("x").y_label("y");
}

/// Standardized values and their row-standardized spatial lag.
std::pair<std::vector<double>, std::vector<double>> standardized_lag(const std::vector<double>& v,
                                                                     const linalg::DenseMatrix<double>& w) {
  const std::size_t n = v.size();
  double mean = 0, scale = 0;
  for (double x : v) mean += x, scale = std::max(scale, std::abs(x));
  mean /= static_cast<double>(n);
  double ss = 0;
  for (double x : v) ss += (x - mean) * (x - mean);
  if (!(ss > 1e-24 * scale * scale * static_cast<double>(n))) throw std::invalid_argument("plot_moran_scatter: values are constant");
  const double sd = std::sqrt(ss / static_cast<double>(n));
  std::vector<double> z(n), lag(n, 0.0);
  for (std::size_t i = 0; i < n; ++i) z[i] = (v[i] - mean) / sd;
  for (std::size_t i = 0; i < n; ++i) {
    double row = 0;
    for (std::size_t j = 0; j < n; ++j) row += w(i, j);
    if (!(row > 0)) throw std::invalid_argument("plot_moran_scatter: every location needs a neighbour");
    for (std::size_t j = 0; j < n; ++j) lag[i] += w(i, j) / row * z[j];
  }
  return {z, lag};
}

RGBA quadrant_color(LisaQuadrant q) {
  switch (q) {
  case LisaQuadrant::high_high: return {215, 48, 39};
  case LisaQuadrant::low_low: return {49, 54, 149};
  case LisaQuadrant::high_low: return {244, 165, 130};
  case LisaQuadrant::low_high: return {146, 197, 222};
  }
  return kLight;
}

} // namespace

RPlot plot_variogram(const std::vector<VariogramBin>& bins, const std::vector<VariogramModel>& models, bool show_pairs) {
  if (bins.empty()) throw std::invalid_argument("plot_variogram: no bins");
  std::vector<double> directions;
  for (const auto& b : bins) {
    const bool seen = std::ranges::any_of(directions, [&](double d) {
      return (std::isnan(d) && std::isnan(b.direction)) || d == b.direction;
    });
    if (!seen) directions.push_back(b.direction);
  }
  if (!(models.empty() || models.size() == 1 || models.size() == directions.size()))
    throw std::invalid_argument("plot_variogram: give no model, one model, or one per direction");
  const bool directional = !(directions.size() == 1 && std::isnan(directions[0]));
  double hmax = 0, gmax = 0;
  for (const auto& b : bins) hmax = std::max({hmax, b.distance, b.upper}), gmax = std::max(gmax, b.gamma);
  auto p = RPlot::create();
  for (std::size_t d = 0; d < directions.size(); ++d) {
    const RGBA c = directional ? graphics::class_color(d) : kBlue;
    std::vector<double> x, y;
    for (const auto& b : bins)
      if ((std::isnan(directions[d]) && std::isnan(b.direction)) || b.direction == directions[d])
        if (b.pairs > 0 && std::isfinite(b.gamma)) x.push_back(b.distance), y.push_back(b.gamma);
    const std::string label = directional ? std::format("azimuth {:g}°", directions[d]) : "empirical";
    p.points(x, y, label, c, 5);
  }
  const auto curve = [&](const VariogramModel& m, RGBA c, const std::string& label) {
    std::vector<double> h, g;
    for (int k = 0; k <= 200; ++k) {
      const double v = hmax * k / 200.0;
      h.push_back(v), g.push_back(variogram_model_value(m, std::max(v, 1e-12 * hmax)));
      gmax = std::max(gmax, g.back());
    }
    p.lines(h, g, label, c, 1.6);
  };
  std::string subtitle;
  if (models.size() == 1) {
    const auto& m = models[0];
    p.abline_h(m.nugget + m.partial_sill, kLight, 1.0);
    curve(m, kInk, "model");
    subtitle = std::format("{}: nugget {:.3g}, partial sill {:.3g}, range {:.3g}; grey: sill", kind_name(m.kind), m.nugget,
                           m.partial_sill, m.range);
  } else {
    for (std::size_t d = 0; d < models.size(); ++d)
      curve(models[d], graphics::class_color(d),
            std::format("{} range {:.3g}", kind_name(models[d].kind), models[d].range));
    if (!models.empty()) subtitle = "lines: fitted model per direction";
  }
  if (show_pairs) {
    for (const auto& b : bins)
      if (b.pairs > 0 && std::isfinite(b.gamma))
        p.text(b.distance, b.gamma + 0.05 * gmax, std::to_string(b.pairs), kGrey, 9);
    subtitle += subtitle.empty() ? "labels: pairs per bin" : "; labels: pairs per bin";
  }
  const double rows = static_cast<double>(directions.size() + models.size());
  p.title(directional ? "Directional variograms" : "Variogram")
      .subtitle(subtitle)
      .x_label("Lag distance")
      .y_label("Semivariance")
      .x_limits(0, hmax * 1.03)
      .y_limits(0, gmax * (1.12 + 0.08 * rows));
  return p;
}

RLayout plot_kriging(const linalg::DenseMatrix<double>& coordinates, const std::vector<double>& values,
                     const std::vector<double>& x, const std::vector<double>& y, const KrigingResult& result) {
  check_coordinates(coordinates, values.size(), "plot_kriging");
  if (x.size() < 2 || y.size() < 2) throw std::invalid_argument("plot_kriging: need at least two grid points per side");
  const std::size_t nx = x.size(), ny = y.size();
  if (result.prediction.size() != nx * ny || result.variance.size() != nx * ny)
    throw std::invalid_argument("plot_kriging: the result must hold one prediction per grid point");
  std::vector<std::vector<double>> pred(nx, std::vector<double>(ny)), se = pred;
  double se_max = 0;
  for (std::size_t i = 0; i < nx; ++i)
    for (std::size_t j = 0; j < ny; ++j) {
      pred[i][j] = result.prediction[i * ny + j];
      se[i][j] = std::sqrt(std::max(result.variance[i * ny + j], 0.0));
      if (std::isfinite(se[i][j])) se_max = std::max(se_max, se[i][j]);
    }
  std::vector<double> sx(values.size()), sy(values.size());
  for (std::size_t i = 0; i < values.size(); ++i) sx[i] = coordinates(i, 0), sy[i] = coordinates(i, 1);
  const auto panel = [&](const std::vector<std::vector<double>>& z, const std::string& title, const std::string& sub,
                         const std::string& bar, std::vector<RGBA> palette) {
    auto p = RPlot::create();
    graphics::FilledContourOptions o;
    double lo = std::numeric_limits<double>::infinity(), hi = -lo;
    for (const auto& row : z)
      for (double v : row)
        if (std::isfinite(v)) lo = std::min(lo, v), hi = std::max(hi, v);
    if (!(hi > lo)) hi = lo + 1;
    o.scale = graphics::ColorScale::sequential(lo, hi, std::move(palette));
    o.color_bar = true, o.color_bar_label = bar;
    graphics::add_filled_contours(p, x, y, z, o);
    p.points(sx, sy, kInk, 3.5);
    p.title(title).subtitle(sub).x_label("x").y_label("y").aspect(1);
    return p;
  };
  auto left = panel(pred, "Kriging prediction", std::format("{} samples (dots)", values.size()), "prediction", {});
  auto right = panel(se, "Kriging standard error", std::format("largest {:.3g}, far from the samples", se_max), "SE",
                     {{255, 247, 236}, {253, 187, 132}, {239, 101, 72}, {153, 0, 0}});
  auto layout = RLayout::create(1, 2);
  layout.add(left).add(right).size(1300, 560).fit_panels();
  return layout;
}

RPlot plot_moran_scatter(const std::vector<double>& values, const linalg::DenseMatrix<double>& weights,
                         const std::string& title) {
  check_weights(weights, values.size(), "plot_moran_scatter");
  const auto [z, lag] = standardized_lag(values, weights);
  double zz = 0, zl = 0;
  for (std::size_t i = 0; i < z.size(); ++i) zz += z[i] * z[i], zl += z[i] * lag[i];
  const double slope = zl / zz;
  double lim = 0;
  for (std::size_t i = 0; i < z.size(); ++i) lim = std::max({lim, std::abs(z[i]), std::abs(lag[i])});
  lim *= 1.08;
  auto p = RPlot::create();
  p.abline_h(0, kLight, 1.0).abline_v(0, kLight, 1.0);
  p.points(z, lag, kPoint, 4);
  p.lines({-lim, lim}, {-slope * lim, slope * lim}, kRed, 1.5);
  p.title(title)
      .subtitle(std::format("slope = Moran's I = {:.3f} (row-standardized weights)", slope))
      .x_label("Standardized value")
      .y_label("Spatial lag")
      .x_limits(-lim, lim)
      .y_limits(-lim, lim);
  return p;
}

RLayout plot_lisa(const linalg::DenseMatrix<double>& coordinates, const std::vector<double>& values,
                  const linalg::DenseMatrix<double>& weights, const LocalStatisticOptions& options, double alpha,
                  double cell_size) {
  check_coordinates(coordinates, values.size(), "plot_lisa");
  if (!(alpha > 0 && alpha < 1)) throw std::invalid_argument("plot_lisa: alpha must lie in (0, 1)");
  if (cell_size < 0) throw std::invalid_argument("plot_lisa: negative cell size");
  const auto local = local_morans_i(values, weights, options);
  const bool permuted = options.permutations > 0;
  std::vector<RGBA> colors;
  std::map<LisaQuadrant, std::size_t> counts;
  for (const auto& l : local) {
    const double pv = permuted ? l.permutation_p_value : l.p_value;
    const bool sig = pv < alpha;
    colors.push_back(sig ? quadrant_color(l.quadrant) : RGBA{229, 231, 235});
    if (sig) ++counts[l.quadrant];
  }
  auto scatter = plot_moran_scatter(values, weights);
  const auto [z, lag] = standardized_lag(values, weights);
  scatter.points_colored(z, lag, colors, 4.5);
  auto map = RPlot::create();
  draw_cells(map, coordinates, colors, cell_size);
  // Legend: one invisible-sized labelled point per category.
  const std::array<std::pair<LisaQuadrant, const char*>, 4> names{
      {{LisaQuadrant::high_high, "high-high"}, {LisaQuadrant::low_low, "low-low"},
       {LisaQuadrant::high_low, "high-low"}, {LisaQuadrant::low_high, "low-high"}}};
  for (const auto& [q, name] : names)
    map.points({coordinates(0, 0)}, {coordinates(0, 1)}, std::format("{} ({})", name, counts[q]), quadrant_color(q), 0.01);
  map.points({coordinates(0, 0)}, {coordinates(0, 1)}, "not significant", RGBA{229, 231, 235}, 0.01);
  map.title("LISA cluster map")
      .subtitle(std::format("local Moran p < {:g} ({}), unadjusted", alpha, permuted ? "permutation" : "normal"));
  finish_map(map, coordinates, cell_size, 0.45);
  auto layout = RLayout::create(1, 2);
  layout.add(scatter).add(map).size(1300, 560).fit_panels();
  return layout;
}

RLayout plot_point_pattern_functions(const linalg::DenseMatrix<double>& points, const RectangleWindow& window,
                                     const std::vector<double>& r, std::size_t simulations, std::uint64_t seed) {
  struct Spec {
    PointPatternSummary kind;
    const char* title;
    const char* ylabel;
    bool centre;
  };
  const std::array<Spec, 4> specs{{{PointPatternSummary::k, "Ripley's K", "K(r)", false},
                                   {PointPatternSummary::l, "Besag's L, centred", "L(r) − r", true},
                                   {PointPatternSummary::g, "Nearest-neighbour G", "G(r)", false},
                                   {PointPatternSummary::f, "Empty-space F", "F(r)", false}}};
  auto layout = RLayout::create(2, 2);
  std::uint64_t s = seed;
  for (const auto& spec : specs) {
    auto e = csr_envelope(points, window, r, spec.kind, simulations, s++);
    if (spec.centre)
      for (std::size_t k = 0; k < r.size(); ++k)
        e.observed[k] -= r[k], e.theoretical[k] -= r[k], e.lower[k] -= r[k], e.upper[k] -= r[k];
    std::vector<double> px, py, rx, obs, th;
    std::size_t above = 0, below = 0;
    for (std::size_t k = 0; k < r.size(); ++k)
      if (std::isfinite(e.lower[k]) && std::isfinite(e.observed[k])) {
        px.push_back(r[k]), py.push_back(e.lower[k]);
        rx.push_back(r[k]), obs.push_back(e.observed[k]), th.push_back(e.theoretical[k]);
        above += e.observed[k] > e.upper[k], below += e.observed[k] < e.lower[k];
      }
    for (std::size_t k = r.size(); k-- > 0;)
      if (std::isfinite(e.upper[k]) && std::isfinite(e.observed[k])) px.push_back(r[k]), py.push_back(e.upper[k]);
    auto p = RPlot::create();
    p.polygon(px, py, with_alpha(kGrey, 0.25), true);
    const bool first = spec.kind == PointPatternSummary::k;
    if (first)
      p.lines(rx, th, "CSR", kRed, 1.3).lines(rx, obs, "observed", kBlue, 1.8);
    else
      p.lines(rx, th, kRed, 1.3).lines(rx, obs, kBlue, 1.8);
    p.title(spec.title)
        .subtitle(std::format("above envelope at {}, below at {} of {} distances", above, below, rx.size()))
        .x_label("r")
        .y_label(spec.ylabel);
    if (first) {
      double top = 0;
      for (double v : py) top = std::max(top, v);
      for (double v : obs) top = std::max(top, v);
      p.y_limits(0, top * 1.25);  // room for the legend
    }
    if (first) p.subtitle(std::format("grey: {} CSR simulations; above at {}, below at {} of {} r", simulations, above,
                                      below, rx.size()));
    layout.add(p);
  }
  layout.size(1200, 900).fit_panels();
  return layout;
}

RPlot plot_intensity(const linalg::DenseMatrix<double>& points, const RectangleWindow& window,
                     const KernelIntensityOptions& options, std::size_t grid) {
  if (grid < 2) throw std::invalid_argument("plot_intensity: grid must be at least 2");
  const double dx = (window.xmax - window.xmin) / static_cast<double>(grid);
  const double dy = (window.ymax - window.ymin) / static_cast<double>(grid);
  std::vector<double> x(grid), y(grid);
  for (std::size_t i = 0; i < grid; ++i)
    x[i] = window.xmin + (static_cast<double>(i) + 0.5) * dx, y[i] = window.ymin + (static_cast<double>(i) + 0.5) * dy;
  const auto z = kernel_intensity(points, window, x, y, options);
  double integral = 0;
  for (const auto& row : z)
    for (double v : row) integral += v * dx * dy;
  const double sigma = std::isnan(options.bandwidth)
                           ? std::min(window.xmax - window.xmin, window.ymax - window.ymin) / 8
                           : options.bandwidth;
  auto p = RPlot::create();
  graphics::FilledContourOptions o;
  o.color_bar = true, o.color_bar_label = "intensity";
  graphics::add_filled_contours(p, x, y, z, o);
  std::vector<double> px(points.rows()), py(points.rows());
  for (std::size_t i = 0; i < points.rows(); ++i) px[i] = points(i, 0), py[i] = points(i, 1);
  p.points(px, py, RGBA{255, 255, 255, 0.9}, 3.5).points(px, py, kInk, 1.8);
  p.title("Kernel intensity")
      .subtitle(std::format("Gaussian σ = {:.3g}{}; integral {:.1f} for {} points", sigma,
                            options.edge_correction ? ", edge-corrected" : "", integral, points.rows()))
      .x_label("x")
      .y_label("y")
      .aspect(1);
  return p;
}

RPlot plot_weights_graph(const linalg::DenseMatrix<double>& coordinates, const linalg::DenseMatrix<double>& weights,
                         const std::string& title) {
  const std::size_t n = coordinates.rows();
  check_coordinates(coordinates, n, "plot_weights_graph");
  check_weights(weights, n, "plot_weights_graph");
  std::vector<double> mx0, my0, mx1, my1, ox0, oy0, ox1, oy1, ix, iy;
  std::size_t neighbours = 0;
  for (std::size_t i = 0; i < n; ++i) {
    std::size_t k = 0;
    for (std::size_t j = 0; j < n; ++j) {
      if (j != i && (weights(i, j) != 0 || weights(j, i) != 0)) ++k;
      if (weights(i, j) != 0 && j != i) ++neighbours;
      if (j <= i) continue;
      const bool a = weights(i, j) != 0, b = weights(j, i) != 0;
      if (a && b)
        mx0.push_back(coordinates(i, 0)), my0.push_back(coordinates(i, 1)), mx1.push_back(coordinates(j, 0)),
            my1.push_back(coordinates(j, 1));
      else if (a || b)
        ox0.push_back(coordinates(i, 0)), oy0.push_back(coordinates(i, 1)), ox1.push_back(coordinates(j, 0)),
            oy1.push_back(coordinates(j, 1));
    }
    if (k == 0) ix.push_back(coordinates(i, 0)), iy.push_back(coordinates(i, 1));
  }
  auto p = RPlot::create();
  if (!mx0.empty()) p.segments(mx0, my0, mx1, my1, kGrey, 1.0);
  if (!ox0.empty()) p.segments(ox0, oy0, ox1, oy1, kRed, 1.0);
  std::vector<double> x(n), y(n);
  for (std::size_t i = 0; i < n; ++i) x[i] = coordinates(i, 0), y[i] = coordinates(i, 1);
  p.points(x, y, kInk, 3.5);
  if (!ix.empty()) p.points(ix, iy, kRed, 9).points(ix, iy, RGBA{255, 255, 255}, 6).points(ix, iy, kInk, 3.5);
  p.title(title).subtitle(std::format("{} locations; {} links ({} one-way); mean {:.2f} neighbours; {} isolated", n,
                                      mx0.size() + ox0.size(), ox0.size(),
                                      static_cast<double>(neighbours) / static_cast<double>(n), ix.size()));
  finish_map(p, coordinates, 0);
  return p;
}

RPlot plot_spatial_values(const linalg::DenseMatrix<double>& coordinates, const std::vector<double>& values,
                          const std::string& title, double cell_size, bool diverging) {
  check_coordinates(coordinates, values.size(), "plot_spatial_values");
  if (cell_size < 0) throw std::invalid_argument("plot_spatial_values: negative cell size");
  double lo = std::numeric_limits<double>::infinity(), hi = -lo;
  for (double v : values)
    if (std::isfinite(v)) lo = std::min(lo, v), hi = std::max(hi, v);
  if (!std::isfinite(lo)) throw std::invalid_argument("plot_spatial_values: no finite values");
  graphics::ColorScale scale;
  if (diverging) {
    const double m = std::max({std::abs(lo), std::abs(hi), 1e-12});
    scale = graphics::ColorScale::diverging(-m, m, 0);
  } else {
    scale = graphics::ColorScale::sequential(lo, hi > lo ? hi : lo + 1);
  }
  std::vector<RGBA> colors;
  for (double v : values) colors.push_back(scale(v));
  auto p = RPlot::create();
  draw_cells(p, coordinates, colors, cell_size);
  p.title(title);
  finish_map(p, coordinates, cell_size);
  graphics::add_color_bar(p, scale, {});
  return p;
}

RLayout plot_spatial_residuals(const linalg::DenseMatrix<double>& coordinates, const std::vector<double>& residuals,
                               const linalg::DenseMatrix<double>& weights, double cell_size, const std::string& title) {
  auto map = plot_spatial_values(coordinates, residuals, title, cell_size, true);
  const auto moran = morans_i(residuals, row_standardize(weights), {.permutations = 999, .seed = 1});
  map.subtitle(std::format("Moran's I {:.3f}, permutation p = {:.3f}", moran.statistic, moran.permutation_p_value));
  auto scatter = plot_moran_scatter(residuals, weights, "Moran scatterplot of residuals");
  auto layout = RLayout::create(1, 2);
  layout.add(map).add(scatter).size(1300, 560).fit_panels();
  return layout;
}

} // namespace datamunge::stats
