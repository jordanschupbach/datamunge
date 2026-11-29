/// @file filter_plots.cpp
/// @brief Implementation of the estimator figures.

#include <datamunge/filter/filter_plots.hpp>

#include <datamunge/plot/heatmap.hpp>
#include <datamunge/plot/log_axis.hpp>
#include <datamunge/plot/palette.hpp>
#include <datamunge/random/noncentral_distributions.hpp>

#include <algorithm>
#include <cmath>
#include <format>
#include <numbers>
#include <stdexcept>

namespace datamunge::filter {

namespace g = graphics;
using Matrix = std::vector<std::vector<double>>;

namespace {
std::string compact(double v) {
  const double a = std::abs(v);
  return a != 0 && (a < 1e-3 || a >= 1e6) ? std::format("{:.2e}", v) : g::format_value(v, 3);
}
std::string percent(double share) { return g::format_value(100 * share, 1) + "%"; }

Matrix multiply(const Matrix& a, const Matrix& b) {
  if (a.empty() || b.empty() || a[0].size() != b.size()) throw std::invalid_argument("filter plots: matrix shapes do not match");
  Matrix c(a.size(), std::vector<double>(b[0].size(), 0));
  for (std::size_t i = 0; i < a.size(); ++i)
    for (std::size_t k = 0; k < b.size(); ++k)
      for (std::size_t j = 0; j < b[0].size(); ++j) c[i][j] += a[i][k] * b[k][j];
  return c;
}
Matrix transpose(const Matrix& a) {
  Matrix t(a.empty() ? 0 : a[0].size(), std::vector<double>(a.size()));
  for (std::size_t i = 0; i < a.size(); ++i)
    for (std::size_t j = 0; j < a[i].size(); ++j) t[j][i] = a[i][j];
  return t;
}
/// Gauss–Jordan inverse with partial pivoting.
Matrix inverse(Matrix a) {
  const std::size_t n = a.size();
  Matrix inv(n, std::vector<double>(n, 0));
  for (std::size_t i = 0; i < n; ++i) {
    if (a[i].size() != n) throw std::invalid_argument("filter plots: matrix is not square");
    inv[i][i] = 1;
  }
  for (std::size_t c = 0; c < n; ++c) {
    std::size_t p = c;
    for (std::size_t r = c + 1; r < n; ++r)
      if (std::abs(a[r][c]) > std::abs(a[p][c])) p = r;
    if (!(std::abs(a[p][c]) > 0)) throw std::invalid_argument("filter plots: singular innovation covariance");
    std::swap(a[p], a[c]), std::swap(inv[p], inv[c]);
    const double d = a[c][c];
    for (std::size_t j = 0; j < n; ++j) a[c][j] /= d, inv[c][j] /= d;
    for (std::size_t r = 0; r < n; ++r)
      if (r != c) {
        const double f = a[r][c];
        for (std::size_t j = 0; j < n; ++j) a[r][j] -= f * a[c][j], inv[r][j] -= f * inv[c][j];
      }
  }
  return inv;
}
Matrix innovation_covariance(const Matrix& P, const Matrix& H, const Matrix& R) {
  auto S = multiply(multiply(H, P), transpose(H));
  if (S.size() != R.size() || (!R.empty() && R[0].size() != S.size())) throw std::invalid_argument("filter plots: R does not match H");
  for (std::size_t i = 0; i < S.size(); ++i)
    for (std::size_t j = 0; j < S.size(); ++j) S[i][j] += R[i][j];
  return S;
}
std::vector<double> time_axis(const std::vector<double>& t, std::size_t n) {
  if (!t.empty()) {
    if (t.size() != n) throw std::invalid_argument("filter plots: one time per step");
    return t;
  }
  std::vector<double> out(n);
  for (std::size_t i = 0; i < n; ++i) out[i] = double(i + 1);
  return out;
}
}  // namespace

FilterTrack filter_track(const std::string& name, const std::vector<KalmanState>& states, std::size_t coordinate) {
  FilterTrack t{name, {}, {}};
  for (const auto& s : states) {
    if (coordinate >= s.x.size() || coordinate >= s.P.size() || coordinate >= s.P[coordinate].size())
      throw std::invalid_argument("filter_track: a state lacks the coordinate");
    if (s.P[coordinate][coordinate] < 0) throw std::invalid_argument("filter_track: negative variance");
    t.mean.push_back(s.x[coordinate]), t.sd.push_back(std::sqrt(s.P[coordinate][coordinate]));
  }
  return t;
}

g::RPlot plot_filter_track(const std::vector<FilterTrack>& tracks, const FilterTrackOptions& o) {
  if (tracks.empty()) throw std::invalid_argument("plot_filter_track: no tracks");
  if (!(o.band_z >= 0)) throw std::invalid_argument("plot_filter_track: band_z must be non-negative");
  const std::size_t n = tracks[0].mean.size();
  for (const auto& t : tracks)
    if (t.mean.size() != n || (!t.sd.empty() && t.sd.size() != n)) throw std::invalid_argument("plot_filter_track: tracks differ in length");
  if ((!o.truth.empty() && o.truth.size() != n) || (!o.measurements.empty() && o.measurements.size() != n))
    throw std::invalid_argument("plot_filter_track: truth and measurements need one value per step");
  const bool window = std::isfinite(o.y_range[0]) && std::isfinite(o.y_range[1]);
  if (window && !(o.y_range[1] > o.y_range[0])) throw std::invalid_argument("plot_filter_track: y_range must be increasing");
  const auto clamp = [&](double v) { return window ? std::clamp(v, o.y_range[0], o.y_range[1]) : v; };
  const auto clamped = [&](std::vector<double> v) {
    for (auto& x : v) x = clamp(x);
    return v;
  };
  const auto t = time_axis(o.time, n);
  auto p = g::RPlot::create();
  double lo = INFINITY, hi = -INFINITY;
  const auto span = [&](double v) {
    if (std::isfinite(v)) lo = std::min(lo, v), hi = std::max(hi, v);
  };
  for (std::size_t k = 0; k < tracks.size(); ++k) {
    if (tracks[k].sd.empty() || o.band_z == 0) continue;
    std::vector<double> l(n), u(n);
    for (std::size_t i = 0; i < n; ++i)
      l[i] = clamp(tracks[k].mean[i] - o.band_z * tracks[k].sd[i]), u[i] = clamp(tracks[k].mean[i] + o.band_z * tracks[k].sd[i]);
    const auto c = g::class_color(k);
    p.ribbon(t, l, u, g::RGBA{c.r, c.g, c.b, 0.14});
    for (std::size_t i = 0; i < n; ++i) span(l[i]), span(u[i]);
  }
  if (!o.measurements.empty()) {
    std::vector<double> mx, my;
    for (std::size_t i = 0; i < n; ++i)
      if (std::isfinite(o.measurements[i])) mx.push_back(t[i]), my.push_back(clamp(o.measurements[i])), span(my.back());
    if (!mx.empty()) p.points(mx, my, "measurements", g::RGBA{100, 116, 139}, 3.0);
  }
  if (!o.truth.empty()) {
    p.lines(t, clamped(o.truth), "truth", g::RGBA{17, 24, 39}, 1.6);
    for (double v : o.truth) span(clamp(v));
  }
  std::string sub;
  for (std::size_t k = 0; k < tracks.size(); ++k) {
    const auto& tr = tracks[k];
    p.lines(t, clamped(tr.mean), tr.name, g::class_color(k), 2.0);
    for (double v : tr.mean) span(clamp(v));
    if (o.truth.empty()) continue;
    double se = 0;
    std::size_t inside = 0;
    for (std::size_t i = 0; i < n; ++i) {
      const double e = tr.mean[i] - o.truth[i];
      se += e * e;
      if (!tr.sd.empty()) inside += std::abs(e) <= o.band_z * tr.sd[i];
    }
    sub += std::format("{}{} {}", sub.empty() ? "" : ", ", tr.name, compact(std::sqrt(se / double(n))));
    if (!tr.sd.empty()) sub += " (" + percent(double(inside) / double(n)) + ")";
  }
  if (!sub.empty()) sub = (std::ranges::any_of(tracks, [](const auto& tr) { return !tr.sd.empty(); }) ? std::format("RMSE (share inside ±{} sd): ", compact(o.band_z)) : "RMSE: ") + sub;
  if (window) p.y_limits(o.y_range[0], o.y_range[1] + 0.3 * (o.y_range[1] - o.y_range[0]));
  else if (std::isfinite(lo)) p.y_limits(lo - 0.05 * (hi - lo + 1e-12), hi + 0.3 * (hi - lo + 1e-12));
  p.title(o.title).x_label("time").y_label(o.y_label);
  if (!sub.empty()) p.subtitle(sub);
  p.size(950, 520);
  return p;
}

Innovations kalman_innovations(const std::vector<KalmanState>& predicted, const Matrix& measurements, const Matrix& H, const Matrix& R) {
  if (predicted.size() != measurements.size()) throw std::invalid_argument("kalman_innovations: one predicted state per measurement");
  Innovations out;
  for (std::size_t k = 0; k < predicted.size(); ++k) {
    const auto& s = predicted[k];
    if (H.empty() || H[0].size() != s.x.size() || measurements[k].size() != H.size()) throw std::invalid_argument("kalman_innovations: shapes do not match H");
    std::vector<double> nu(H.size());
    for (std::size_t i = 0; i < H.size(); ++i) {
      double hx = 0;
      for (std::size_t j = 0; j < s.x.size(); ++j) hx += H[i][j] * s.x[j];
      nu[i] = measurements[k][i] - hx;
    }
    out.nu.push_back(std::move(nu));
    out.S.push_back(innovation_covariance(s.P, H, R));
  }
  return out;
}

std::vector<double> normalized_innovation_squared(const Innovations& in) {
  if (in.nu.size() != in.S.size()) throw std::invalid_argument("normalized_innovation_squared: one covariance per innovation");
  std::vector<double> out;
  for (std::size_t k = 0; k < in.nu.size(); ++k) {
    if (in.S[k].size() != in.nu[k].size()) throw std::invalid_argument("normalized_innovation_squared: covariance shape does not match");
    const auto Si = inverse(in.S[k]);
    double q = 0;
    for (std::size_t i = 0; i < in.nu[k].size(); ++i)
      for (std::size_t j = 0; j < in.nu[k].size(); ++j) q += in.nu[k][i] * Si[i][j] * in.nu[k][j];
    out.push_back(q);
  }
  return out;
}

g::RLayout plot_innovations(const Innovations& in, std::size_t max_lag, const std::string& title) {
  const std::size_t n = in.nu.size();
  if (n < 3) throw std::invalid_argument("plot_innovations: need at least three steps");
  if (max_lag == 0) throw std::invalid_argument("plot_innovations: max_lag must be positive");
  const auto nis = normalized_innovation_squared(in);
  const std::size_t m = in.nu[0].size();
  std::vector<double> t(n), v(n), lo(n), hi(n);
  std::size_t inside = 0;
  for (std::size_t k = 0; k < n; ++k) {
    t[k] = double(k + 1), v[k] = in.nu[k][0];
    const double b = 2 * std::sqrt(in.S[k][0][0]);
    lo[k] = -b, hi[k] = b, inside += std::abs(v[k]) <= b;
  }
  auto a = g::RPlot::create();
  a.ribbon(t, lo, hi, g::RGBA{37, 99, 235, 0.15}).lines(t, v, "innovation", g::class_color(0), 1.4).points(t, v, g::class_color(0), 3.0);
  const double top = std::max(std::ranges::max(hi), std::ranges::max(v)), bottom = std::min(std::ranges::min(lo), std::ranges::min(v));
  a.y_limits(bottom - 0.05 * (top - bottom), top + 0.1 * (top - bottom));
  a.title("Innovation and ±2√S").x_label("step").y_label(m > 1 ? "innovation, component 1" : "innovation");
  a.subtitle(std::format("{} of {} inside ±2√S ({})", inside, n, percent(double(inside) / double(n))));
  // Autocorrelation of the normalized first component.
  std::vector<double> z(n);
  for (std::size_t k = 0; k < n; ++k) z[k] = v[k] / std::sqrt(in.S[k][0][0]);
  double mean = 0;
  for (double x : z) mean += x / double(n);
  double c0 = 0;
  for (double x : z) c0 += (x - mean) * (x - mean);
  const std::size_t L = std::min(max_lag, n - 1);
  std::vector<double> lags, acf;
  std::string outside;
  const double bound = 1.96 / std::sqrt(double(n));
  for (std::size_t l = 1; l <= L; ++l) {
    double c = 0;
    for (std::size_t k = l; k < n; ++k) c += (z[k] - mean) * (z[k - l] - mean);
    lags.push_back(double(l)), acf.push_back(c0 > 0 ? c / c0 : 0);
    if (std::abs(acf.back()) > bound) outside += (outside.empty() ? "" : ", ") + std::to_string(l);
  }
  auto b = g::RPlot::create();
  b.bars(lags, acf, "", g::class_color(0), 0.5);
  b.lines({0.5, double(L) + 0.5}, {bound, bound}, "", g::RGBA{220, 38, 38}, 1.2).lines({0.5, double(L) + 0.5}, {-bound, -bound}, "", g::RGBA{220, 38, 38}, 1.2);
  const double ab = std::max({bound, std::abs(std::ranges::min(acf)), std::abs(std::ranges::max(acf))});
  b.y_limits(-1.1 * ab, 1.3 * ab).title("Autocorrelation of ν/√S").x_label("lag").y_label("autocorrelation");
  b.subtitle(outside.empty() ? std::format("no lag outside ±{}", compact(bound)) : std::format("outside ±{} at lag {}", compact(bound), outside));
  // NIS with chi-square limits.
  const double dof = double(m);
  const double plo = random::noncentral_chi_square_quantile(0.025, dof, 0), phi = random::noncentral_chi_square_quantile(0.975, dof, 0);
  const double alo = random::noncentral_chi_square_quantile(0.025, dof * double(n), 0) / double(n),
               ahi = random::noncentral_chi_square_quantile(0.975, dof * double(n), 0) / double(n);
  double avg = 0;
  std::size_t above = 0;
  for (double q : nis) avg += q / double(n), above += q > phi;
  auto c = g::RPlot::create();
  c.lines({1, double(n)}, {phi, phi}, "95% per step", g::RGBA{220, 38, 38}, 1.2).lines({1, double(n)}, {plo, plo}, "", g::RGBA{220, 38, 38}, 1.2);
  c.ribbon({1, double(n)}, {alo, alo}, {ahi, ahi}, g::RGBA{22, 163, 74, 0.25});
  c.lines({1, double(n)}, {avg, avg}, "time average", g::RGBA{22, 163, 74}, 2.0);
  c.points(t, nis, "NIS", g::class_color(0), 3.0);
  c.y_limits(0, std::max(std::ranges::max(nis), phi) * 1.3).title("Normalized innovation squared").x_label("step").y_label(std::format("NIS (χ² with {} df)", m));
  c.subtitle(std::format("mean {} (95% range {} to {}); {} of {} above {}", compact(avg), compact(alo), compact(ahi), above, n, compact(phi)));
  auto layout = g::RLayout::create(1, 3);
  layout.add(a).add(b).add(c).title(title).size(1450, 460).fit_panels();
  return layout;
}

CovarianceEllipse state_ellipse(const std::string& name, const KalmanState& s, std::size_t i, std::size_t j) {
  if (i >= s.x.size() || j >= s.x.size() || s.P.size() < s.x.size()) throw std::invalid_argument("state_ellipse: the state lacks a coordinate");
  return {name, {s.x[i], s.x[j]}, {{{s.P[i][i], s.P[i][j]}, {s.P[j][i], s.P[j][j]}}}};
}

g::RPlot plot_covariance_ellipses(const std::vector<CovarianceEllipse>& es, const CovarianceEllipseOptions& o) {
  if (es.empty()) throw std::invalid_argument("plot_covariance_ellipses: no ellipses");
  if (!(o.level > 0 && o.level < 1)) throw std::invalid_argument("plot_covariance_ellipses: level must lie in (0, 1)");
  const double r = std::sqrt(-2 * std::log(1 - o.level));  // chi-square(2) quantile, square-rooted
  std::vector<std::string> names;
  for (const auto& e : es)
    if (std::ranges::find(names, e.name) == names.end()) names.push_back(e.name);
  auto p = g::RPlot::create();
  double xlo = INFINITY, xhi = -INFINITY, ylo = INFINITY, yhi = -INFINITY;
  if (std::isfinite(o.band_center)) {
    if (!(o.band_sd > 0)) throw std::invalid_argument("plot_covariance_ellipses: band_sd must be positive");
    xlo = std::min(xlo, o.band_center - 3 * o.band_sd), xhi = std::max(xhi, o.band_center + 3 * o.band_sd);
  }
  std::vector<std::vector<double>> px(es.size()), py(es.size());
  std::vector<double> areas(names.size(), 0);
  for (std::size_t k = 0; k < es.size(); ++k) {
    const auto& e = es[k];
    const double a = e.cov[0][0], b = 0.5 * (e.cov[0][1] + e.cov[1][0]), d = e.cov[1][1];
    const double tr = 0.5 * (a + d), disc = std::sqrt(std::max(0.0, 0.25 * (a - d) * (a - d) + b * b));
    const double l1 = tr + disc, l2 = tr - disc;
    if (!(l2 >= -1e-12 * std::max(1.0, l1)) || !std::isfinite(l1)) throw std::invalid_argument("plot_covariance_ellipses: covariance must be positive semi-definite");
    const double th = 0.5 * std::atan2(2 * b, a - d), s1 = std::sqrt(std::max(l1, 0.0)), s2 = std::sqrt(std::max(l2, 0.0));
    for (int q = 0; q <= 120; ++q) {
      const double u = 2 * std::numbers::pi * q / 120, cx = r * s1 * std::cos(u), cy = r * s2 * std::sin(u);
      px[k].push_back(e.mean[0] + cx * std::cos(th) - cy * std::sin(th));
      py[k].push_back(e.mean[1] + cx * std::sin(th) + cy * std::cos(th));
      xlo = std::min(xlo, px[k].back()), xhi = std::max(xhi, px[k].back()), ylo = std::min(ylo, py[k].back()), yhi = std::max(yhi, py[k].back());
    }
    areas[std::ranges::find(names, e.name) - names.begin()] = std::numbers::pi * r * r * s1 * s2;
  }
  if (!std::isfinite(ylo)) ylo = -1, yhi = 1;
  const double sx = std::max(xhi - xlo, 1e-12), sy = std::max(yhi - ylo, 1e-12);
  ylo -= 0.05 * sy, yhi += 0.35 * sy;
  if (std::isfinite(o.band_center)) {
    // One-dimensional half-width covering `level`: Φ⁻¹((1 + level)/2), by bisection on erf.
    double lo = 0, hi = 10;
    for (int it = 0; it < 200; ++it) {
      const double mid = 0.5 * (lo + hi);
      (std::erf(mid / std::sqrt(2.0)) < o.level ? lo : hi) = mid;
    }
    const double w = 0.5 * (lo + hi) * o.band_sd;
    p.rectangles({o.band_center - w}, {ylo}, {o.band_center + w}, {yhi}, o.band_name, g::RGBA{245, 158, 11, 0.22});
    p.lines({o.band_center, o.band_center}, {ylo, yhi}, "", g::RGBA{217, 119, 6}, 1.2);
  }
  if (o.connect_means && es.size() > 1) {
    std::vector<double> mx, my;
    for (const auto& e : es) mx.push_back(e.mean[0]), my.push_back(e.mean[1]);
    p.lines(mx, my, "", g::RGBA{148, 163, 184}, 1.0);
  }
  std::vector<char> labelled(names.size(), 0);
  for (std::size_t k = 0; k < es.size(); ++k) {
    const auto ni = std::size_t(std::ranges::find(names, es[k].name) - names.begin());
    const auto c = g::class_color(ni);
    p.lines(px[k], py[k], labelled[ni] ? "" : es[k].name, c, 2.0).points({es[k].mean[0]}, {es[k].mean[1]}, c, 4.0);
    labelled[ni] = 1;
  }
  std::string sub = std::format("{}% ellipses", g::format_value(100 * o.level, 1));
  for (std::size_t i = 0; i < names.size(); ++i) sub += std::format("{} {} {}", i ? "," : "; area", names[i], compact(areas[i]));
  p.x_limits(xlo - 0.05 * sx, xhi + 0.05 * sx).y_limits(ylo, yhi).title(o.title).subtitle(sub).x_label(o.x_label).y_label(o.y_label).size(760, 600);
  return p;
}

Matrix kalman_gain(const Matrix& P, const Matrix& H, const Matrix& R) {
  if (H.empty() || P.size() != H[0].size()) throw std::invalid_argument("kalman_gain: P does not match H");
  return multiply(multiply(P, transpose(H)), inverse(innovation_covariance(P, H, R)));
}

g::RLayout plot_gain_traces(const std::vector<Matrix>& gains, const std::vector<KalmanState>& filtered, const std::vector<KalmanState>& predicted,
                            const std::vector<std::string>& names, const std::string& title) {
  const std::size_t n = gains.size();
  if (n == 0 || filtered.size() != n || (!predicted.empty() && predicted.size() != n)) throw std::invalid_argument("plot_gain_traces: one gain and state per step");
  const std::size_t rows = gains[0].size(), cols = rows ? gains[0][0].size() : 0;
  if (rows == 0 || cols == 0) throw std::invalid_argument("plot_gain_traces: empty gain");
  for (const auto& K : gains) {
    if (K.size() != rows) throw std::invalid_argument("plot_gain_traces: gains differ in shape");
    for (const auto& r : K)
      if (r.size() != cols) throw std::invalid_argument("plot_gain_traces: gains differ in shape");
  }
  const std::size_t d = filtered[0].x.size();
  if (!names.empty() && names.size() != d) throw std::invalid_argument("plot_gain_traces: one name per state coordinate");
  const auto name = [&](std::size_t i) { return names.empty() ? "x" + std::to_string(i) : names[i]; };
  std::vector<double> t(n);
  for (std::size_t k = 0; k < n; ++k) t[k] = double(k + 1);
  auto a = g::RPlot::create();
  std::string fin;
  std::size_t settled = 1;
  double glo = INFINITY, ghi = -INFINITY;
  for (std::size_t i = 0; i < rows; ++i)
    for (std::size_t j = 0; j < cols; ++j) {
      std::vector<double> v(n);
      for (std::size_t k = 0; k < n; ++k) v[k] = gains[k][i][j], glo = std::min(glo, v[k]), ghi = std::max(ghi, v[k]);
      const std::string label = cols == 1 ? std::format("K[{}] ({})", i, name(i)) : std::format("K[{}][{}]", i, j);
      a.lines(t, v, label, g::class_color(i * cols + j), 2.0);
      fin += std::format("{}{} {}", fin.empty() ? "final " : ", ", cols == 1 && rows > 1 ? std::format("K[{}]", i) : std::format("K[{}][{}]", i, j), compact(v.back()));
      // Settling: first step after which this entry stays within 1% of its final value.
      std::size_t s = n;
      while (s > 0 && std::abs(v[s - 1] - v.back()) <= 0.01 * std::abs(v.back())) --s;
      settled = std::max(settled, s + 1);
    }
  a.y_limits(std::min(0.0, glo), ghi + 0.35 * (ghi - std::min(0.0, glo) + 1e-12)).title("Kalman gain").x_label("step").y_label("gain entry");
  a.subtitle(fin + (settled <= n ? std::format("; within 1% of final from step {}", settled) : ""));
  auto b = g::RPlot::create();
  double lo = INFINITY, hi = -INFINITY;
  std::string vs;
  for (std::size_t i = 0; i < d; ++i) {
    std::vector<double> f(n), p;
    for (std::size_t k = 0; k < n; ++k) {
      const double v = filtered[k].P.at(i).at(i);
      if (!(v > 0)) throw std::invalid_argument("plot_gain_traces: variances must be positive");
      f[k] = std::log10(v), lo = std::min(lo, f[k]), hi = std::max(hi, f[k]);
      if (!predicted.empty()) {
        const double q = predicted[k].P.at(i).at(i);
        if (!(q > 0)) throw std::invalid_argument("plot_gain_traces: variances must be positive");
        p.push_back(std::log10(q)), lo = std::min(lo, p.back()), hi = std::max(hi, p.back());
      }
    }
    const auto c = g::class_color(i);
    if (!p.empty()) b.lines(t, p, std::format("{} predicted", name(i)), g::RGBA{c.r, c.g, c.b, 0.4}, 1.4);
    b.lines(t, f, std::format("{} filtered", name(i)), g::class_color(i), 2.0);
    vs += std::format("{}{} {}", vs.empty() ? "final variance " : ", ", name(i), compact(filtered.back().P[i][i]));
  }
  const auto ticks = g::log10_ticks(std::pow(10.0, lo), std::pow(10.0, std::max(hi, lo + 1e-9)));
  b.y_ticks(ticks.positions, ticks.labels).y_limits(lo - 0.05 * (hi - lo + 1e-9), hi + 0.35 * (hi - lo + 1e-9));
  b.title("State variance").x_label("step").y_label("variance (log scale)").subtitle(vs);
  auto layout = g::RLayout::create(1, 2);
  layout.add(a).add(b).title(title).size(1200, 460).fit_panels();
  return layout;
}

ParticleStep particle_step(const ParticleFilter& pf, std::size_t coordinate) {
  const auto& ps = pf.weighted_particles();
  if (ps.empty()) throw std::invalid_argument("particle_step: no update yet");
  ParticleStep s;
  for (const auto& p : ps) {
    if (coordinate >= p.size()) throw std::invalid_argument("particle_step: missing coordinate");
    s.values.push_back(p[coordinate]);
  }
  s.weights = pf.weighted_weights();
  return s;
}

g::RLayout plot_particle_filter(const std::vector<ParticleStep>& steps, const ParticlePlotOptions& o) {
  const std::size_t T = steps.size();
  if (T == 0) throw std::invalid_argument("plot_particle_filter: no steps");
  const std::size_t N = steps[0].values.size();
  if (N == 0) throw std::invalid_argument("plot_particle_filter: no particles");
  if (!o.truth.empty() && o.truth.size() != T) throw std::invalid_argument("plot_particle_filter: one true value per step");
  std::vector<std::vector<double>> w(T);
  std::vector<double> mean(T), ess(T), time(T);
  for (std::size_t k = 0; k < T; ++k) {
    const auto& s = steps[k];
    if (s.values.size() != N || s.weights.size() != N) throw std::invalid_argument("plot_particle_filter: the particle count must not change");
    double sum = 0;
    for (double x : s.weights) {
      if (!(x >= 0) || !std::isfinite(x)) throw std::invalid_argument("plot_particle_filter: weights must be non-negative");
      sum += x;
    }
    if (!(sum > 0)) throw std::invalid_argument("plot_particle_filter: all weights are zero");
    double sq = 0;
    for (std::size_t i = 0; i < N; ++i) {
      const double v = s.weights[i] / sum;
      w[k].push_back(v), mean[k] += v * s.values[i], sq += v * v;
    }
    ess[k] = 1 / sq, time[k] = double(k + 1);
  }
  // 1. Cloud.
  auto c = g::RPlot::create();
  std::vector<double> cx, cy;
  const std::size_t stride = std::max<std::size_t>(1, (N + o.max_drawn - 1) / std::max<std::size_t>(o.max_drawn, 1));
  const bool window = std::isfinite(o.y_range[0]) && std::isfinite(o.y_range[1]);
  if (window && !(o.y_range[1] > o.y_range[0])) throw std::invalid_argument("plot_particle_filter: y_range must be increasing");
  const auto clamp = [&](double v) { return window ? std::clamp(v, o.y_range[0], o.y_range[1]) : v; };
  for (std::size_t k = 0; k < T; ++k)
    for (std::size_t i = 0; i < N; i += stride) cx.push_back(time[k]), cy.push_back(clamp(steps[k].values[i]));
  c.points(cx, cy, "particles", g::RGBA{100, 116, 139, 0.25}, 2.2);
  if (!o.truth.empty()) c.lines(time, o.truth, "truth", g::RGBA{17, 24, 39}, 1.6);
  std::vector<double> drawn_mean;
  for (double m : mean) drawn_mean.push_back(clamp(m));
  c.lines(time, drawn_mean, "weighted mean", g::class_color(1), 2.0);
  const auto [lo, hi] = std::ranges::minmax(cy);
  const double tlo = window ? o.y_range[0] : o.truth.empty() ? lo : std::min(lo, std::ranges::min(o.truth)),
               thi = window ? o.y_range[1] : o.truth.empty() ? hi : std::max(hi, std::ranges::max(o.truth));
  c.y_limits(tlo - (window ? 0 : 0.05) * (thi - tlo + 1e-12), thi + 0.3 * (thi - tlo + 1e-12)).title("Particles before resampling").x_label("step").y_label(o.y_label);
  if (!o.truth.empty()) {
    double se = 0;
    for (std::size_t k = 0; k < T; ++k) se += (mean[k] - o.truth[k]) * (mean[k] - o.truth[k]);
    c.subtitle(std::format("mean RMSE {}; {} of {} drawn", compact(std::sqrt(se / double(T))), (N + stride - 1) / stride, N));
  } else {
    c.subtitle(std::format("{} of {} particles drawn", (N + stride - 1) / stride, N));
  }
  // 2. ESS.
  auto e = g::RPlot::create();
  e.lines({1, double(T)}, {double(N), double(N)}, "N", g::RGBA{148, 163, 184}, 1.2);
  e.lines({1, double(T)}, {double(N) / 10, double(N) / 10}, "N/10", g::RGBA{220, 38, 38}, 1.2);
  e.lines(time, ess, "ESS", g::class_color(0), 2.0).points(time, ess, g::class_color(0), 3.0);
  std::string low;
  std::size_t nlow = 0;
  for (std::size_t k = 0; k < T; ++k)
    if (ess[k] < double(N) / 10) {
      if (++nlow <= 6) low += (low.empty() ? "" : ", ") + std::to_string(k + 1);
    }
  if (nlow > 6) low += std::format(" (+{} more)", nlow - 6);
  const auto [elo, ehi] = std::ranges::minmax(ess);
  e.y_limits(0, double(N) * 1.4).title("Effective sample size").x_label("step").y_label("1 / Σ w²");
  e.subtitle(std::format("ESS {} to {} of {}; below N/10 at {}", compact(elo), compact(ehi), N, low.empty() ? "no step" : "step " + low));
  // 3. Weight histograms of N·w at chosen steps (log10 scale on x).
  auto hsteps = o.histogram_steps;
  if (hsteps.empty()) hsteps = T >= 3 ? std::vector<std::size_t>{0, T / 2, T - 1} : (T == 2 ? std::vector<std::size_t>{0, 1} : std::vector<std::size_t>{0});
  auto h = g::RPlot::create();
  std::string top;
  const int bins = 24;
  const double blo = -4, bhi = std::log10(double(N)) + 0.05;  // N·w from 10⁻⁴ (and below) to N
  const double bw = (bhi - blo) / bins;
  double ymax = 0;
  for (std::size_t q = 0; q < hsteps.size(); ++q) {
    const auto k = hsteps[q];
    if (k >= T) throw std::invalid_argument("plot_particle_filter: histogram step out of range");
    std::vector<double> count(bins, 0);
    for (double v : w[k]) {
      const double lx = std::log10(std::max(v * double(N), 1e-4));
      count[std::min<std::size_t>(bins - 1, std::size_t(std::max(0.0, (lx - blo) / bw)))] += 1;
    }
    std::vector<double> sx, sy;
    for (int b = 0; b < bins; ++b) {
      sx.push_back(blo + b * bw), sy.push_back(count[b]);
      sx.push_back(blo + (b + 1) * bw), sy.push_back(count[b]);
      ymax = std::max(ymax, count[b]);
    }
    h.lines(sx, sy, std::format("step {}", k + 1), g::class_color(q + 2), 1.8);
    top += std::format("{}step {} {}", top.empty() ? "largest N·w: " : ", ", k + 1, compact(std::ranges::max(w[k]) * double(N)));
  }
  const auto ticks = g::log10_ticks(1e-4, double(N));
  h.x_ticks(ticks.positions, ticks.labels).y_limits(0, ymax * 1.4).title("Scaled weights N·w").x_label("N·w (log scale; 1 is uniform, below 1e-4 at the left)").y_label("particles");
  h.subtitle(top);
  auto layout = g::RLayout::create(1, 3);
  layout.add(c).add(e).add(h).title(o.title).size(1450, 470).fit_panels();
  return layout;
}

g::RLayout plot_filter_comparison(const std::vector<FilterRun>& runs, const std::vector<double>& truth, std::size_t c, const std::string& title) {
  if (runs.empty()) throw std::invalid_argument("plot_filter_comparison: no runs");
  const std::size_t T = truth.size();
  if (T == 0) throw std::invalid_argument("plot_filter_comparison: no steps");
  std::vector<double> t(T);
  for (std::size_t k = 0; k < T; ++k) t[k] = double(k + 1);
  auto a = g::RPlot::create();
  auto b = g::RPlot::create();
  const double lo95 = random::noncentral_chi_square_quantile(0.025, double(T), 0) / double(T),
               hi95 = random::noncentral_chi_square_quantile(0.975, double(T), 0) / double(T);
  std::string rm;
  double elo = INFINITY, ehi = -INFINITY;
  std::size_t inside = 0;
  std::vector<double> bx, by;
  std::vector<std::string> names;
  for (std::size_t r = 0; r < runs.size(); ++r) {
    const auto& run = runs[r];
    if (run.states.size() != T) throw std::invalid_argument("plot_filter_comparison: every run needs one state per step");
    std::vector<double> le(T);
    double se = 0, nees = 0;
    for (std::size_t k = 0; k < T; ++k) {
      const auto& s = run.states[k];
      if (c >= s.x.size() || c >= s.P.size() || c >= s.P[c].size()) throw std::invalid_argument("plot_filter_comparison: missing coordinate");
      if (!(s.P[c][c] > 0)) throw std::invalid_argument("plot_filter_comparison: variances must be positive");
      const double e = s.x[c] - truth[k];
      se += e * e, nees += e * e / s.P[c][c] / double(T);
      le[k] = std::log10(std::max(std::abs(e), 1e-12));
      elo = std::min(elo, le[k]), ehi = std::max(ehi, le[k]);
    }
    a.lines(t, le, run.name, g::class_color(r), 1.8);
    rm += std::format("{}{} {}", rm.empty() ? "RMSE: " : ", ", run.name, compact(std::sqrt(se / double(T))));
    bx.push_back(double(r)), by.push_back(nees), names.push_back(run.name);
    inside += nees >= lo95 && nees <= hi95;
  }
  const auto ticks = g::log10_ticks(std::pow(10.0, elo), std::pow(10.0, std::max(ehi, elo + 1e-9)));
  a.y_ticks(ticks.positions, ticks.labels).y_limits(elo - 0.05 * (ehi - elo + 1e-9), ehi + 0.4 * (ehi - elo + 1e-9));
  a.title("Absolute error").x_label("step").y_label("|estimate − truth| (log scale)").subtitle(rm);
  // NEES on a log scale only when the values span more than a factor of 20 (inconsistent filters).
  const double vmin = std::min(lo95, std::ranges::min(by)), vmax = std::max(hi95, std::ranges::max(by));
  const bool logy = vmax / std::max(vmin, 1e-12) > 20;
  const auto Y = [&](double v) { return logy ? std::log10(std::max(v, 1e-6)) : v; };
  const double ylo = logy ? Y(vmin) : 0, yhi = Y(vmax);
  b.rectangles({-0.5}, {Y(lo95)}, {double(runs.size()) - 0.5}, {Y(hi95)}, "95% range if consistent", g::RGBA{22, 163, 74, 0.22});
  b.lines({-0.5, double(runs.size()) - 0.5}, {Y(1), Y(1)}, "", g::RGBA{22, 163, 74}, 1.2);
  for (std::size_t r = 0; r < runs.size(); ++r) b.points({bx[r]}, {Y(by[r])}, g::class_color(r), 7.0);
  b.x_ticks(bx, names).x_limits(-0.5, double(runs.size()) - 0.5);
  if (logy) {
    const auto nt = g::log10_ticks(vmin, vmax);
    b.y_ticks(nt.positions, nt.labels);
  }
  b.y_limits(ylo - (logy ? 0.1 * (yhi - ylo) : 0), yhi + 0.35 * (yhi - ylo + 1e-9)).title("Average NEES").x_label("filter")
      .y_label(logy ? "mean e²/P (log scale)" : "mean e²/P");
  std::string vals;
  for (std::size_t r = 0; r < runs.size(); ++r) vals += std::format("{}{} {}", r ? ", " : "", names[r], compact(by[r]));
  b.subtitle(std::format("{}; {} of {} inside {} to {}", vals, inside, runs.size(), compact(lo95), compact(hi95)));
  auto layout = g::RLayout::create(1, 2);
  layout.add(a).add(b).title(title).size(1300, 480).fit_panels();
  return layout;
}

}  // namespace datamunge::filter
