/// @file density_layers.cpp
/// @brief Hexagonal binning, 2-D densities, covariance ellipses, ridgelines and marginal plots.

#include <datamunge/plot/density_layers.hpp>

#include <algorithm>
#include <cmath>
#include <map>
#include <numbers>
#include <stdexcept>

namespace datamunge::graphics {
namespace {

/// @brief Throws unless x and y are nonempty, equally long and finite.
/// @param x First coordinate vector.
/// @param y Second coordinate vector.
/// @param minimum Minimum length.
/// @param who Function name for the message.
/// @throws std::invalid_argument On violation.
void require_xy(const std::vector<double>& x, const std::vector<double>& y, std::size_t minimum, const char* who) {
  if (x.size() != y.size() || x.size() < minimum)
    throw std::invalid_argument(std::string(who) + ": need equally long coordinate vectors with enough points");
  for (std::size_t i = 0; i < x.size(); ++i)
    if (!std::isfinite(x[i]) || !std::isfinite(y[i])) throw std::invalid_argument(std::string(who) + ": nonfinite coordinate");
}

/// @brief Sample mean.
/// @param v Values (nonempty).
/// @return The mean.
double mean_of(const std::vector<double>& v) {
  double s = 0;
  for (double a : v) s += a;
  return s / static_cast<double>(v.size());
}

/// @brief Linear-interpolation quantile (R type 7) of sorted values.
/// @param sorted Sorted values (nonempty).
/// @param p Probability in [0, 1].
/// @return The quantile.
double quantile_sorted(const std::vector<double>& sorted, double p) {
  const double h  = p * static_cast<double>(sorted.size() - 1);
  const auto   lo = static_cast<std::size_t>(std::floor(h));
  const auto   hi = std::min(lo + 1, sorted.size() - 1);
  return sorted[lo] + (h - static_cast<double>(lo)) * (sorted[hi] - sorted[lo]);
}

/// @brief Default categorical fills for stacked groups.
/// @return Eight distinguishable colours.
const std::vector<RGBA>& group_palette() {
  static const std::vector<RGBA> p{{37, 99, 235}, {234, 88, 12}, {22, 163, 74}, {147, 51, 234},
                                   {220, 38, 38}, {8, 145, 178}, {202, 138, 4}, {219, 39, 119}};
  return p;
}

} // namespace

double silverman_bandwidth(const std::vector<double>& sample) {
  if (sample.size() < 2) throw std::invalid_argument("silverman_bandwidth: need at least 2 values");
  auto         s = sample;
  std::ranges::sort(s);
  const double m = mean_of(s);
  double       ss = 0;
  for (double v : s) ss += (v - m) * (v - m);
  const double sd  = std::sqrt(ss / static_cast<double>(s.size() - 1));
  const double iqr = quantile_sorted(s, 0.75) - quantile_sorted(s, 0.25);
  double       a   = std::min(sd, iqr / 1.34);
  if (!(a > 0)) a = sd > 0 ? sd : 1.0;
  return 0.9 * a * std::pow(static_cast<double>(s.size()), -0.2);
}

std::vector<double> kernel_density(const std::vector<double>& sample, const std::vector<double>& grid, double bandwidth) {
  if (sample.size() < 2) throw std::invalid_argument("kernel_density: need at least 2 values");
  if (bandwidth < 0) throw std::invalid_argument("kernel_density: bandwidth must be nonnegative");
  const double h = bandwidth > 0 ? bandwidth : silverman_bandwidth(sample);
  const double c = 1.0 / (static_cast<double>(sample.size()) * h * std::sqrt(2 * std::numbers::pi));
  std::vector<double> out(grid.size());
  for (std::size_t g = 0; g < grid.size(); ++g) {
    double s = 0;
    for (double v : sample) {
      const double u = (grid[g] - v) / h;
      s += std::exp(-0.5 * u * u);
    }
    out[g] = c * s;
  }
  return out;
}

HexbinResult hexbin(const std::vector<double>& x, const std::vector<double>& y, std::size_t gridsize) {
  require_xy(x, y, 1, "hexbin");
  gridsize = std::max<std::size_t>(gridsize, 1);
  const auto [xmin_it, xmax_it] = std::ranges::minmax_element(x);
  const auto [ymin_it, ymax_it] = std::ranges::minmax_element(y);
  double xmin = *xmin_it, xmax = *xmax_it, ymin = *ymin_it, ymax = *ymax_it;
  if (xmax == xmin) xmin -= 0.5, xmax += 0.5;
  if (ymax == ymin) ymin -= 0.5, ymax += 0.5;
  const double ny = std::max(1.0, std::round(static_cast<double>(gridsize) / std::sqrt(3.0)));
  const double w = (xmax - xmin) / static_cast<double>(gridsize), h = (ymax - ymin) / ny;
  std::map<std::pair<long, long>, std::size_t> counts;  // key: (2i, 2j) lattice 1, (2i+1, 2j+1) lattice 2
  for (std::size_t k = 0; k < x.size(); ++k) {
    const double u = (x[k] - xmin) / w, v = (y[k] - ymin) / h;
    const double i1 = std::round(u), j1 = std::round(v);
    const double i2 = std::floor(u) + 0.5, j2 = std::floor(v) + 0.5;
    const double d1 = (u - i1) * (u - i1) + 3 * (v - j1) * (v - j1);
    const double d2 = (u - i2) * (u - i2) + 3 * (v - j2) * (v - j2);
    const auto key = d1 <= d2 ? std::pair{static_cast<long>(2 * i1), static_cast<long>(2 * j1)}
                              : std::pair{static_cast<long>(2 * i2), static_cast<long>(2 * j2)};
    ++counts[key];
  }
  HexbinResult r;
  r.width  = w;
  r.height = h;
  r.box    = {xmin, xmax, ymin, ymax};
  for (const auto& [key, n] : counts) {
    r.cells.push_back({xmin + 0.5 * static_cast<double>(key.first) * w, ymin + 0.5 * static_cast<double>(key.second) * h, n});
  }
  return r;
}

HexbinResult add_hexbin(RPlot& plot, const std::vector<double>& x, const std::vector<double>& y,
                        const HexbinOptions& options) {
  auto r = hexbin(x, y, options.gridsize);
  std::vector<double> values;
  for (const auto& c : r.cells) {
    values.push_back(options.log_counts ? std::log10(static_cast<double>(c.count)) : static_cast<double>(c.count));
  }
  const ColorScale scale = options.scale ? *options.scale : ColorScale::fit(values);
  // Vertex offsets in (u, v) for a pointy-top hexagon of circumradius 1/sqrt(3) after v *= sqrt(3).
  static constexpr double du[6] = {0.0, 0.5, 0.5, 0.0, -0.5, -0.5};
  static constexpr double dv[6] = {1.0 / 3, 1.0 / 6, -1.0 / 6, -1.0 / 3, -1.0 / 6, 1.0 / 6};
  for (std::size_t k = 0; k < r.cells.size(); ++k) {
    std::vector<double> px(6), py(6);
    for (int m = 0; m < 6; ++m) {
      px[m] = r.cells[k].x + du[m] * r.width * 1.02;
      py[m] = r.cells[k].y + dv[m] * r.height * 1.02;
    }
    plot.polygon(px, py, scale(values[k]), true);
  }
  plot.x_limits(r.box[0] - 0.5 * r.width, r.box[1] + 0.5 * r.width);
  plot.y_limits(r.box[2] - 0.5 * r.height, r.box[3] + 0.5 * r.height);
  if (options.color_bar) add_color_bar(plot, scale, {.label = options.log_counts ? "log10 count" : options.color_bar_label});
  return r;
}

Density2D kernel_density_2d(const std::vector<double>& x, const std::vector<double>& y, std::size_t n, double bandwidth_x,
                            double bandwidth_y) {
  require_xy(x, y, 2, "kernel_density_2d");
  n = std::max<std::size_t>(n, 2);
  Density2D d;
  d.bandwidth_x = bandwidth_x > 0 ? bandwidth_x : silverman_bandwidth(x);
  d.bandwidth_y = bandwidth_y > 0 ? bandwidth_y : silverman_bandwidth(y);
  const auto [x0, x1] = std::ranges::minmax(x);
  const auto [y0, y1] = std::ranges::minmax(y);
  for (std::size_t k = 0; k < n; ++k) {
    const double t = static_cast<double>(k) / static_cast<double>(n - 1);
    d.x.push_back(x0 - 3 * d.bandwidth_x + t * (x1 - x0 + 6 * d.bandwidth_x));
    d.y.push_back(y0 - 3 * d.bandwidth_y + t * (y1 - y0 + 6 * d.bandwidth_y));
  }
  const double c = 1.0 / (static_cast<double>(x.size()) * 2 * std::numbers::pi * d.bandwidth_x * d.bandwidth_y);
  auto at = [&](double px, double py) {
    double s = 0;
    for (std::size_t k = 0; k < x.size(); ++k) {
      const double u = (px - x[k]) / d.bandwidth_x, v = (py - y[k]) / d.bandwidth_y;
      s += std::exp(-0.5 * (u * u + v * v));
    }
    return c * s;
  };
  d.z.assign(n, std::vector<double>(n));
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < n; ++j) d.z[i][j] = at(d.x[i], d.y[j]);
  for (std::size_t k = 0; k < x.size(); ++k) d.at_points.push_back(at(x[k], y[k]));
  return d;
}

std::vector<double> density_levels(const Density2D& density, const std::vector<double>& coverage) {
  if (density.at_points.empty()) throw std::invalid_argument("density_levels: density has no point values");
  auto sorted = density.at_points;
  std::ranges::sort(sorted);
  std::vector<double> out;
  for (double p : coverage) {
    if (!(p > 0 && p < 1)) throw std::invalid_argument("density_levels: coverage must lie in (0, 1)");
    out.push_back(quantile_sorted(sorted, 1 - p));
  }
  return out;
}

Density2D add_density_contours(RPlot& plot, const std::vector<double>& x, const std::vector<double>& y,
                               const std::vector<double>& coverage, RGBA color, double stroke_width) {
  auto d = kernel_density_2d(x, y);
  // RPlot::contour() takes rows of y holding x samples.
  std::vector<std::vector<double>> zt(d.y.size(), std::vector<double>(d.x.size()));
  for (std::size_t i = 0; i < d.x.size(); ++i)
    for (std::size_t j = 0; j < d.y.size(); ++j) zt[j][i] = d.z[i][j];
  for (double level : density_levels(d, coverage)) plot.contour(d.x, d.y, zt, level, color, stroke_width);
  return d;
}

double ellipse_radius(double level) {
  if (!(level > 0 && level < 1)) throw std::invalid_argument("ellipse_radius: level must lie in (0, 1)");
  return std::sqrt(-2.0 * std::log1p(-level));
}

std::array<std::vector<double>, 2> ellipse_points(std::array<double, 2> center, std::array<double, 3> covariance,
                                                 double radius, std::size_t segments) {
  const double sxx = covariance[0], sxy = covariance[1], syy = covariance[2];
  if (!(radius >= 0) || !(sxx >= 0) || !(syy >= 0) || sxy * sxy > sxx * syy * (1 + 1e-12))
    throw std::invalid_argument("ellipse_points: covariance must be positive semidefinite and radius nonnegative");
  segments = std::max<std::size_t>(segments, 8);
  const double l11 = std::sqrt(sxx);
  const double l21 = l11 > 0 ? sxy / l11 : 0.0;
  const double l22 = std::sqrt(std::max(0.0, syy - l21 * l21));
  std::array<std::vector<double>, 2> out;
  for (std::size_t k = 0; k <= segments; ++k) {
    const double t = 2 * std::numbers::pi * static_cast<double>(k % segments) / static_cast<double>(segments);
    const double a = radius * std::cos(t), b = radius * std::sin(t);
    out[0].push_back(center[0] + l11 * a);
    out[1].push_back(center[1] + l21 * a + l22 * b);
  }
  for (auto& v : out)
    for (auto& e : v)
      if (std::abs(e) < 1e-12) e = 0.0;
  return out;
}

std::array<std::vector<double>, 2> add_ellipse(RPlot& plot, const std::vector<double>& x, const std::vector<double>& y,
                                               double level, EllipseKind kind, RGBA color, double fill_alpha) {
  require_xy(x, y, 3, "add_ellipse");
  const double mx = mean_of(x), my = mean_of(y), n = static_cast<double>(x.size());
  double       sxx = 0, sxy = 0, syy = 0;
  for (std::size_t k = 0; k < x.size(); ++k) {
    sxx += (x[k] - mx) * (x[k] - mx), sxy += (x[k] - mx) * (y[k] - my), syy += (y[k] - my) * (y[k] - my);
  }
  double div = n - 1;
  if (kind == EllipseKind::mean) div *= n;
  auto pts = ellipse_points({mx, my}, {sxx / div, sxy / div, syy / div}, ellipse_radius(level));
  if (fill_alpha > 0) plot.polygon(pts[0], pts[1], RGBA{color.r, color.g, color.b, fill_alpha}, true);
  plot.lines(pts[0], pts[1], color, 1.5);
  return pts;
}

RPlot& add_ridgeline(RPlot& plot, const std::vector<std::vector<double>>& groups, const std::vector<std::string>& labels,
                     const RidgelineOptions& options) {
  if (groups.empty()) throw std::invalid_argument("add_ridgeline: need at least one group");
  if (!labels.empty() && labels.size() != groups.size()) throw std::invalid_argument("add_ridgeline: one label per group");
  double lo = std::numeric_limits<double>::infinity(), hi = -lo, hmax = 0;
  std::vector<double> bw(groups.size());
  for (std::size_t g = 0; g < groups.size(); ++g) {
    if (groups[g].size() < 2) throw std::invalid_argument("add_ridgeline: each group needs at least 2 values");
    bw[g] = options.bandwidth > 0 ? options.bandwidth : silverman_bandwidth(groups[g]);
    for (double v : groups[g]) lo = std::min(lo, v - 3 * bw[g]), hi = std::max(hi, v + 3 * bw[g]);
  }
  const std::size_t   m = std::max<std::size_t>(options.points, 16);
  std::vector<double> grid(m);
  for (std::size_t k = 0; k < m; ++k) grid[k] = lo + (hi - lo) * static_cast<double>(k) / static_cast<double>(m - 1);
  std::vector<std::vector<double>> dens(groups.size());
  for (std::size_t g = 0; g < groups.size(); ++g) {
    dens[g] = kernel_density(groups[g], grid, bw[g]);
    hmax    = std::max(hmax, *std::ranges::max_element(dens[g]));
  }
  const auto& pal = options.palette.empty() ? group_palette() : options.palette;
  for (std::size_t r = groups.size(); r-- > 0;) {
    const double top = options.common_scale ? hmax : *std::ranges::max_element(dens[r]);
    std::vector<double> px{grid.front()}, py{static_cast<double>(r)}, lx, ly;
    for (std::size_t k = 0; k < m; ++k) {
      const double yy = static_cast<double>(r) + options.overlap * dens[r][k] / (top > 0 ? top : 1.0);
      px.push_back(grid[k]), py.push_back(yy), lx.push_back(grid[k]), ly.push_back(yy);
    }
    px.push_back(grid.back()), py.push_back(static_cast<double>(r));
    const RGBA c = pal[r % pal.size()];
    plot.polygon(px, py, RGBA{c.r, c.g, c.b, options.fill_alpha}, true);
    plot.lines(lx, ly, RGBA{31, 41, 55}, 1.0);
  }
  std::vector<double>      pos(groups.size());
  std::vector<std::string> names(groups.size());
  for (std::size_t g = 0; g < groups.size(); ++g) {
    pos[g]   = static_cast<double>(g);
    names[g] = labels.empty() ? std::to_string(g + 1) : labels[g];
  }
  plot.y_ticks(pos, names);
  plot.x_limits(lo, hi).y_limits(-0.1, static_cast<double>(groups.size() - 1) + options.overlap + 0.1);
  return plot;
}

RPlot marginal_plot(const std::vector<double>& x, const std::vector<double>& y, const MarginalOptions& options) {
  require_xy(x, y, 2, "marginal_plot");
  auto plot = RPlot::create();
  plot.title("").x_label("x").y_label("y");
  const auto [x0, x1] = std::ranges::minmax(x);
  const auto [y0, y1] = std::ranges::minmax(y);
  const double xs = x1 > x0 ? x1 - x0 : 1.0, ys = y1 > y0 ? y1 - y0 : 1.0;
  const double xlo = x0 - 0.04 * xs, xhi = x1 + 0.04 * xs, ylo = y0 - 0.04 * ys, yhi = y1 + 0.04 * ys;
  const double gap = 0.03, share = options.margin_share;
  const double top_base = yhi + gap * ys, right_base = xhi + gap * xs;
  // Margin shapes as normalized heights over bin edges or density grids.
  auto profile = [&](const std::vector<double>& v, double lo, double hi) {
    std::vector<double> at, height;
    if (options.density) {
      for (std::size_t k = 0; k < 128; ++k) at.push_back(lo + (hi - lo) * static_cast<double>(k) / 127.0);
      height = kernel_density(v, at);
    } else {
      const std::size_t b = std::max<std::size_t>(options.bins, 1);
      height.assign(b, 0.0);
      for (double a : v) height[std::min(b - 1, static_cast<std::size_t>((a - lo) / (hi - lo) * static_cast<double>(b)))] += 1;
      for (std::size_t k = 0; k <= b; ++k) at.push_back(lo + (hi - lo) * static_cast<double>(k) / static_cast<double>(b));
    }
    const double mx = *std::ranges::max_element(height);
    for (auto& h : height) h /= mx > 0 ? mx : 1.0;
    return std::pair{at, height};
  };
  const auto [ax, hx] = profile(x, xlo, xhi);
  const auto [ay, hy] = profile(y, ylo, yhi);
  if (options.density) {
    std::vector<double> px{ax.front()}, py{top_base}, qx{right_base}, qy{ay.front()};
    for (std::size_t k = 0; k < ax.size(); ++k) px.push_back(ax[k]), py.push_back(top_base + share * ys * hx[k]);
    px.push_back(ax.back()), py.push_back(top_base);
    for (std::size_t k = 0; k < ay.size(); ++k) qx.push_back(right_base + share * xs * hy[k]), qy.push_back(ay[k]);
    qx.push_back(right_base), qy.push_back(ay.back());
    plot.polygon(px, py, options.margin_color, true).polygon(qx, qy, options.margin_color, true);
  } else {
    for (std::size_t k = 0; k < hx.size(); ++k) {
      if (hx[k] <= 0) continue;
      const double t = top_base + share * ys * hx[k];
      plot.polygon({ax[k], ax[k + 1], ax[k + 1], ax[k]}, {top_base, top_base, t, t}, options.margin_color, true);
    }
    for (std::size_t k = 0; k < hy.size(); ++k) {
      if (hy[k] <= 0) continue;
      const double r = right_base + share * xs * hy[k];
      plot.polygon({right_base, r, r, right_base}, {ay[k], ay[k], ay[k + 1], ay[k + 1]}, options.margin_color, true);
    }
  }
  plot.points(x, y, options.point_color, 3.0);
  plot.x_limits(xlo, right_base + share * xs * 1.05).y_limits(ylo, top_base + share * ys * 1.05);
  std::vector<double> xt, yt;
  std::vector<std::string> xl, yl;
  for (double t : pretty_ticks(xlo, xhi)) xt.push_back(t), xl.push_back(format_value(t, 3));
  for (double t : pretty_ticks(ylo, yhi)) yt.push_back(t), yl.push_back(format_value(t, 3));
  plot.x_ticks(xt, xl).y_ticks(yt, yl).show_grid(false);
  return plot;
}

} // namespace datamunge::graphics
