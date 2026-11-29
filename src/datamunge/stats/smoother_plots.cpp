/// @file smoother_plots.cpp
/// @brief Figures for GAMs, splines, smoothing-parameter selection, LOWESS, kernel densities and
///        Gaussian processes.

#include <datamunge/stats/smoother_plots.hpp>

#include "model_plot_helpers.hpp"

#include <datamunge/fda/pspline.hpp>
#include <datamunge/linalg/cholesky.hpp>
#include <datamunge/plot/heatmap.hpp>
#include <datamunge/plot/palette.hpp>
#include <datamunge/random/distributions.hpp>
#include <datamunge/stats/regression_plots.hpp>

#include <algorithm>
#include <cmath>
#include <format>
#include <limits>
#include <numbers>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>

namespace datamunge::stats {

using graphics::RGBA;
using graphics::RLayout;
using graphics::RPlot;
using linalg::DenseMatrix;
using namespace plot_detail;

namespace {

void check_level(double level, const char* who) {
  if (!(level > 0 && level < 1)) throw std::invalid_argument(std::string(who) + ": level must be in (0, 1)");
}

std::vector<double> grid_between(double lo, double hi, std::size_t n) {
  std::vector<double> g(n);
  for (std::size_t i = 0; i < n; ++i) g[i] = lo + (hi - lo) * static_cast<double>(i) / static_cast<double>(n - 1);
  return g;
}

double percentile(std::vector<double> v, double p) {
  std::ranges::sort(v);
  const double pos = p * static_cast<double>(v.size() - 1);
  const auto lo = static_cast<std::size_t>(std::floor(pos));
  const auto hi = std::min(lo + 1, v.size() - 1);
  return v[lo] + (pos - static_cast<double>(lo)) * (v[hi] - v[lo]);
}

/// Pointwise percentile band of replicate curves (rows: replicates).
std::pair<std::vector<double>, std::vector<double>> percentile_band(const std::vector<std::vector<double>>& reps,
                                                                    double level) {
  const std::size_t m = reps.front().size();
  std::vector<double> lo(m), hi(m), column(reps.size());
  for (std::size_t j = 0; j < m; ++j) {
    for (std::size_t r = 0; r < reps.size(); ++r) column[r] = reps[r][j];
    lo[j] = percentile(column, (1 - level) / 2), hi[j] = percentile(column, (1 + level) / 2);
  }
  return {lo, hi};
}

std::string fixed(double v, int digits) { return std::format("{:.{}f}", v, digits); }

/// Draws multivariate normal paths N(mean, cov) through a jittered Cholesky factor.
std::vector<std::vector<double>> mvn_paths(const std::vector<double>& mean, DenseMatrix<double> cov, std::size_t count,
                                           std::mt19937_64& rng) {
  const std::size_t n = mean.size();
  double top = 0;
  for (std::size_t i = 0; i < n; ++i) top = std::max(top, cov(i, i));
  double jitter = 1e-10 * std::max(top, 1e-300);
  for (std::size_t i = 0; i < n; ++i) cov(i, i) += jitter;
  auto factor = linalg::cholesky(cov);
  for (int tries = 0; !factor.ok && tries < 8; ++tries) {
    for (std::size_t i = 0; i < n; ++i) cov(i, i) += 9 * jitter;
    jitter *= 10;
    factor = linalg::cholesky(cov);
  }
  if (!factor.ok) throw std::runtime_error("plot_gp_samples: covariance is not positive semidefinite");
  std::normal_distribution<double> z;
  std::vector<std::vector<double>> paths(count, mean);
  for (auto& path : paths) {
    std::vector<double> e(n);
    for (auto& v : e) v = z(rng);
    for (std::size_t i = 0; i < n; ++i)
      for (std::size_t k = 0; k <= i; ++k) path[i] += factor.L(i, k) * e[k];
  }
  return paths;
}

} // namespace

// ---------------------------------------------------------------- GAM

RLayout plot_gam_terms(const AdditiveModel& fit, const std::vector<std::string>& names, double level,
                       std::size_t points) {
  check_level(level, "plot_gam_terms");
  const std::size_t p = fit.term_count();
  if (!names.empty() && names.size() != p) throw std::invalid_argument("plot_gam_terms: one name per predictor");
  if (points < 2) throw std::invalid_argument("plot_gam_terms: need at least two points");
  const auto name = [&](std::size_t j) { return names.empty() ? std::format("x{}", j + 1) : names[j]; };
  const double z = random::normal_quantile((1 + level) / 2);
  const auto r = fit.working_residuals();
  std::vector<RPlot> panels;
  for (std::size_t j = 0; j < p; ++j) {
    const auto& x = fit.predictor(j);
    const auto [lo, hi] = std::ranges::minmax(x);
    const auto grid = grid_between(lo, hi, points);
    const auto f = fit.smooth(j, grid), se = fit.smooth_se(j, grid);
    std::vector<double> upper(points), lower(points);
    for (std::size_t i = 0; i < points; ++i) upper[i] = f[i] + z * se[i], lower[i] = f[i] - z * se[i];
    auto partial = fit.smooth(j, x);
    for (std::size_t i = 0; i < partial.size(); ++i) partial[i] += r[i];
    auto plot = RPlot::create();
    plot.points(x, partial, RGBA{107, 114, 128, 0.45}, 3.0);
    plot.ribbon(grid, lower, upper, RGBA{37, 99, 235, 0.22});
    plot.lines(grid, f, kBlue, 2.4);
    plot.title(fit.term_is_spline(j) ? std::format("s({})", name(j)) : name(j))
        .subtitle(fit.term_is_spline(j) ? std::format("edf {}", fixed(fit.term_edf(j), 2)) : "linear term")
        .x_label(name(j)).y_label("Partial effect");
    panels.push_back(std::move(plot));
  }
  for (std::size_t t = 0; t < fit.tensor_count(); ++t) {
    const auto cols = fit.tensor_predictors(t);
    if (cols.size() != 2) continue;
    const auto& xa = fit.predictor(cols[0]);
    const auto& xb = fit.predictor(cols[1]);
    const auto [alo, ahi] = std::ranges::minmax(xa);
    const auto [blo, bhi] = std::ranges::minmax(xb);
    const std::size_t g = 40;
    const auto ga = grid_between(alo, ahi, g), gb = grid_between(blo, bhi, g);
    std::vector<double> ca, cb;
    for (double a : ga)
      for (double b : gb) ca.push_back(a), cb.push_back(b);
    const auto v = fit.tensor_smooth(t, {ca, cb});
    std::vector<std::vector<double>> zz(g, std::vector<double>(g));
    for (std::size_t i = 0; i < g; ++i)
      for (std::size_t k = 0; k < g; ++k) zz[i][k] = v[i * g + k];
    auto plot = RPlot::create();
    graphics::add_filled_contours(plot, ga, gb, zz,
                                  {.scale = graphics::ColorScale::fit_diverging(v, 0.0), .color_bar = true,
                                   .color_bar_label = "effect"});
    plot.points(xa, xb, RGBA{17, 24, 39, 0.35}, 2.2);
    plot.title(std::format("te({}, {})", name(cols[0]), name(cols[1])))
        .subtitle(std::format("edf {}", fixed(fit.tensor_edf(t), 2)))
        .x_label(name(cols[0])).y_label(name(cols[1]));
    panels.push_back(std::move(plot));
  }
  const std::size_t cols = std::min<std::size_t>(3, panels.size());
  const std::size_t rows = (panels.size() + cols - 1) / cols;
  auto layout = RLayout::create(rows, cols);
  for (const auto& panel : panels) layout.add(panel);
  layout.size(420 * cols, 380 * rows).fit_panels();
  return layout;
}

RLayout plot_gam_check(const AdditiveModel& fit) {
  const auto r = fit.deviance_residuals();
  auto sorted = r;
  std::ranges::sort(sorted);
  const double n = static_cast<double>(r.size());
  std::vector<double> q(r.size());
  for (std::size_t i = 0; i < r.size(); ++i) q[i] = random::normal_quantile((static_cast<double>(i) + 0.5) / n);
  auto qq = RPlot::create();
  // Reference line through the quartiles, as R's qqline().
  const double z1 = random::normal_quantile(0.25), z3 = random::normal_quantile(0.75);
  const double r1 = percentile(sorted, 0.25), r3 = percentile(sorted, 0.75);
  const double slope = (r3 - r1) / (z3 - z1);
  qq.points(q, sorted, kPoint, 4.0).abline(r1 - slope * z1, slope, kRed, 1.5);
  qq.title("Normal QQ").subtitle("deviance residuals; line through the quartiles").x_label("Normal quantile").y_label("Residual");
  auto eta = RPlot::create();
  const auto [elo, ehi] = std::ranges::minmax(fit.linear_predictor());
  eta.lines({elo, ehi}, {0, 0}, kGrey, 1.2).points(fit.linear_predictor(), r, kPoint, 4.0);
  eta.title("Residuals vs linear predictor").x_label("Linear predictor").y_label("Deviance residual");
  auto hist = plot_residual_distribution(r);
  hist.title("Residual histogram").x_label("Deviance residual");
  auto obs = RPlot::create();
  obs.points(fit.fitted_values(), fit.response(), kPoint, 4.0).abline(0.0, 1.0, kRed, 1.5);
  obs.title("Response vs fitted").x_label("Fitted value").y_label("Response");
  auto layout = RLayout::create(2, 2);
  layout.add(qq).add(eta).add(hist).add(obs).size(1000, 820).fit_panels();
  return layout;
}

// ---------------------------------------------------------------- splines

RLayout plot_spline_basis(const fda::BSplineBasis& basis, const std::vector<double>& coefficients, std::size_t points) {
  const std::size_t k = basis.basis_size();
  if (!coefficients.empty() && coefficients.size() != k)
    throw std::invalid_argument("plot_spline_basis: one coefficient per basis function");
  if (points < 2) throw std::invalid_argument("plot_spline_basis: need at least two points");
  const auto [lo, hi] = basis.domain();
  const auto grid = grid_between(lo, hi, points);
  const auto b = basis.evaluate_dense(grid);
  std::vector<double> knots;
  for (double v : basis.knots())
    if (knots.empty() || v != knots.back()) knots.push_back(v);
  auto shapes = RPlot::create();
  for (double v : knots) shapes.lines({v, v}, {0, 1.05}, kLight, 1.0);
  for (std::size_t j = 0; j < k; ++j) {
    std::vector<double> y(points);
    for (std::size_t i = 0; i < points; ++i) y[i] = b(i, j);
    shapes.lines(grid, y, graphics::class_color(j), 2.0);
  }
  shapes.points(knots, std::vector<double>(knots.size(), 0.0), kRed, 5.0);
  shapes.y_limits(-0.05, 1.1);
  shapes.title(std::format("B-spline basis: {} functions of degree {}", k, basis.degree()))
      .subtitle(std::format("red: {} distinct knots", knots.size())).x_label("x").y_label("Basis value");
  auto layout = RLayout::create(1, coefficients.empty() ? 1 : 2);
  layout.add(shapes);
  if (!coefficients.empty()) {
    auto weighted = RPlot::create();
    std::vector<double> total(points, 0.0);
    for (std::size_t j = 0; j < k; ++j) {
      std::vector<double> y(points);
      for (std::size_t i = 0; i < points; ++i) y[i] = coefficients[j] * b(i, j), total[i] += y[i];
      weighted.lines(grid, y, graphics::class_color(j), 1.4);
    }
    weighted.line(grid, total, "sum (the fitted curve)", kInk, 3.0);
    weighted.title("Weighted basis functions").subtitle("each basis function times its coefficient")
        .x_label("x").y_label("Value");
    layout.add(weighted);
  }
  layout.size(coefficients.empty() ? 640 : 1150, 440).fit_panels();
  return layout;
}

SmoothingCriteria pspline_smoothing_criteria(const std::vector<double>& x, const std::vector<double>& y,
                                             const fda::BSplineBasis& basis, std::vector<double> lambdas,
                                             std::size_t penalty_order) {
  if (lambdas.size() < 2) throw std::invalid_argument("pspline_smoothing_criteria: need at least two parameters");
  for (double l : lambdas)
    if (!(l > 0) || !std::isfinite(l)) throw std::invalid_argument("pspline_smoothing_criteria: parameters must be positive");
  std::ranges::sort(lambdas);
  const std::size_t n = y.size(), k = basis.basis_size(), m = penalty_order;
  if (x.size() != n || n <= m + 1) throw std::invalid_argument("pspline_smoothing_criteria: too few observations");
  const auto design = basis.evaluate_dense(x);
  DenseMatrix<double> xtx(k, k, 0.0);
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t a = 0; a < k; ++a)
      if (design(i, a) != 0.0)
        for (std::size_t c = 0; c < k; ++c) xtx(a, c) += design(i, a) * design(i, c);
  const auto penalty = fda::pspline_penalty_matrix(k, m);
  SmoothingCriteria out;
  const double dn = static_cast<double>(n);
  for (double lambda : lambdas) {
    const auto fit = fda::fit_pspline(x, y, basis, {.lambda = lambda, .penalty_order = m});
    const double rss = fit.residual_sum_of_squares, edf = fit.effective_degrees_of_freedom;
    DenseMatrix<double> h(k, k);
    for (std::size_t a = 0; a < k; ++a)
      for (std::size_t c = 0; c < k; ++c) h(a, c) = xtx(a, c) + lambda * penalty(a, c);
    const auto factor = linalg::cholesky(h);
    if (!factor.ok) throw std::runtime_error("pspline_smoothing_criteria: penalized information is singular");
    double logdet = 0;
    for (std::size_t a = 0; a < k; ++a) logdet += 2 * std::log(factor.L(a, a));
    const double phi = (rss + lambda * fit.penalty) / (dn - static_cast<double>(m));
    out.lambda.push_back(lambda);
    out.edf.push_back(edf);
    out.gcv.push_back(dn * rss / ((dn - edf) * (dn - edf)));
    out.aic.push_back(dn * std::log(rss / dn) + 2 * edf);
    out.reml.push_back((dn - static_cast<double>(m)) * std::log(phi) + logdet -
                       static_cast<double>(k - m) * std::log(lambda));
  }
  const auto argmin = [](const std::vector<double>& v) {
    return static_cast<std::size_t>(std::ranges::min_element(v) - v.begin());
  };
  out.best_gcv = argmin(out.gcv), out.best_aic = argmin(out.aic), out.best_reml = argmin(out.reml);
  return out;
}

RLayout plot_smoothing_criteria(const SmoothingCriteria& c) {
  const std::size_t n = c.lambda.size();
  if (n < 2 || c.gcv.size() != n || c.aic.size() != n || c.reml.size() != n || c.edf.size() != n)
    throw std::invalid_argument("plot_smoothing_criteria: need at least two parameters with all scores");
  std::vector<double> t(n);
  for (std::size_t i = 0; i < n; ++i) t[i] = std::log10(c.lambda[i]);
  const auto panel = [&](const std::vector<double>& v, std::size_t best, const std::string& name) {
    auto p = RPlot::create();
    const auto [lo, hi] = std::ranges::minmax(v);
    const double pad = 0.08 * std::max(hi - lo, 1e-12);
    p.lines(t, v, kBlue, 2.2).points({t[best]}, {v[best]}, kRed, 7.0);
    p.lines({t[best], t[best]}, {lo - pad, hi + pad}, kLight, 1.0);
    const std::size_t step = std::max<std::size_t>(1, (n + 5) / 6);
    for (std::size_t i = 0; i < n; i += step) p.text(t[i], hi + 1.8 * pad, fixed(c.edf[i], 1), kInk, 10);
    p.y_limits(lo - pad, hi + 2.8 * pad);
    p.title(name)
        .subtitle(std::format("minimum at log10 lambda {}, edf {}; top: edf", fixed(t[best], 2), fixed(c.edf[best], 1)))
        .x_label("log10 smoothing parameter").y_label(name);
    return p;
  };
  auto layout = RLayout::create(1, 3);
  layout.add(panel(c.gcv, c.best_gcv, "GCV")).add(panel(c.aic, c.best_aic, "AIC"))
      .add(panel(c.reml, c.best_reml, "REML")).size(1350, 440).fit_panels();
  return layout;
}

// ---------------------------------------------------------------- LOWESS

LowessBand lowess_band(const std::vector<double>& x, const std::vector<double>& y, double span, int iterations,
                       std::size_t bootstrap, double level, std::uint64_t seed) {
  check_level(level, "lowess_band");
  LowessBand out{lowess(x, y, span, iterations), {}, {}, span, level};
  if (bootstrap == 0) return out;
  // Residuals in the fit's (sorted) order.
  std::vector<std::size_t> order(x.size());
  std::iota(order.begin(), order.end(), 0);
  std::ranges::stable_sort(order, [&](auto a, auto b) { return x[a] < x[b]; });
  std::vector<double> residual(x.size());
  for (std::size_t k = 0; k < order.size(); ++k) residual[k] = y[order[k]] - out.fit.y[k];
  std::mt19937_64 rng(seed);
  std::uniform_int_distribution<std::size_t> pick(0, residual.size() - 1);
  std::vector<std::vector<double>> reps;
  std::vector<double> ystar(residual.size());
  for (std::size_t b = 0; b < bootstrap; ++b) {
    for (std::size_t k = 0; k < ystar.size(); ++k) ystar[k] = out.fit.y[k] + residual[pick(rng)];
    reps.push_back(lowess(out.fit.x, ystar, span, iterations).y);
  }
  // Refits of a smooth are smoother still, so their percentiles drift off the fit at peaks.
  // Centre the band on the fit: fit + percentiles of each replicate's deviation from the
  // replicate mean.
  std::vector<double> mean(out.fit.y.size(), 0.0);
  for (const auto& r : reps)
    for (std::size_t k = 0; k < mean.size(); ++k) mean[k] += r[k] / static_cast<double>(reps.size());
  for (auto& r : reps)
    for (std::size_t k = 0; k < mean.size(); ++k) r[k] -= mean[k];
  std::tie(out.lower, out.upper) = percentile_band(reps, level);
  for (std::size_t k = 0; k < mean.size(); ++k) out.lower[k] += out.fit.y[k], out.upper[k] += out.fit.y[k];
  return out;
}

RPlot plot_lowess(const std::vector<double>& x, const std::vector<double>& y, const LowessBand& band) {
  if (x.size() != y.size() || x.empty()) throw std::invalid_argument("plot_lowess: x and y differ in size");
  auto plot = RPlot::create();
  plot.points(x, y, RGBA{107, 114, 128, 0.6}, 4.0);
  if (!band.lower.empty()) {
    // The ribbon needs strictly increasing x: keep one point per tied x.
    std::vector<double> bx, blo, bhi;
    for (std::size_t k = 0; k < band.fit.x.size(); ++k)
      if (bx.empty() || band.fit.x[k] > bx.back())
        bx.push_back(band.fit.x[k]), blo.push_back(band.lower[k]), bhi.push_back(band.upper[k]);
    if (bx.size() >= 2) plot.ribbon(bx, blo, bhi, RGBA{37, 99, 235, 0.22});
  }
  plot.lines(band.fit.x, band.fit.y, kBlue, 2.6);
  // Window of the local fit centred at the median x: the q nearest neighbours.
  const std::size_t n = x.size();
  const auto q = std::clamp<std::size_t>(static_cast<std::size_t>(std::lround(band.span * static_cast<double>(n))), 2, n);
  const double centre = band.fit.x[n / 2];
  std::vector<double> d(n);
  for (std::size_t i = 0; i < n; ++i) d[i] = std::abs(x[i] - centre);
  std::ranges::nth_element(d, d.begin() + static_cast<std::ptrdiff_t>(q - 1));
  const double h = d[q - 1];
  const auto [xlo, xhi] = std::ranges::minmax(x);
  const auto [ylo, yhi] = std::ranges::minmax(y);
  const double yr = std::max(yhi - ylo, 1e-12), base = ylo - 0.08 * yr;
  const double a = std::max(xlo, centre - h), b = std::min(xhi, centre + h);
  plot.segments({a, a, b}, {base, base - 0.025 * yr, base - 0.025 * yr}, {b, a, b}, {base, base + 0.025 * yr, base + 0.025 * yr}, kRed, 1.8);
  plot.text(0.5 * (a + b), base - 0.06 * yr, "local window at the median x", kRed, 10);
  plot.y_limits(base - 0.1 * yr, yhi + 0.05 * yr);
  plot.title("LOWESS")
      .subtitle(std::format("span {} ({} of {} points per local fit){}", graphics::format_value(band.span, 3), q, n,
                            band.lower.empty() ? "" : std::format("; {:.0f}% bootstrap band", 100 * band.level)))
      .x_label("x").y_label("y").size(760, 460);
  return plot;
}

// ---------------------------------------------------------------- kernel density

RPlot plot_kde(const GaussianKernelDensity& kde, std::size_t bootstrap, double level, std::uint64_t seed,
               std::size_t points) {
  check_level(level, "plot_kde");
  if (points < 2) throw std::invalid_argument("plot_kde: need at least two points");
  const auto& s = kde.sample();
  const double h = kde.bandwidth();
  const auto [smin, smax] = std::ranges::minmax(s);
  double lo = smin - 3 * h, hi = smax + 3 * h;
  if (kde.boundary()) (kde.boundary()->lower ? lo : hi) = kde.boundary()->location;
  const auto grid = grid_between(lo, hi, points);
  std::vector<double> f(points);
  for (std::size_t i = 0; i < points; ++i) f[i] = kde.density(grid[i]);
  double top = std::ranges::max(f);
  auto plot = RPlot::create();
  if (bootstrap > 0) {
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<std::size_t> pick(0, s.size() - 1);
    std::vector<std::vector<double>> reps;
    std::vector<double> resample(s.size());
    for (std::size_t b = 0; b < bootstrap; ++b) {
      for (auto& v : resample) v = s[pick(rng)];
      const GaussianKernelDensity k(resample, h, kde.boundary());
      std::vector<double> fb(points);
      for (std::size_t i = 0; i < points; ++i) fb[i] = k.density(grid[i]);
      reps.push_back(std::move(fb));
    }
    const auto [blo, bhi] = percentile_band(reps, level);
    top = std::max(top, std::ranges::max(bhi));
    plot.ribbon(grid, blo, bhi, RGBA{37, 99, 235, 0.22});
  }
  plot.lines(grid, f, kBlue, 2.6);
  plot.rug(s, -0.06 * top, -0.015 * top, RGBA{17, 24, 39, 0.7});
  if (kde.boundary()) plot.lines({kde.boundary()->location, kde.boundary()->location}, {-0.06 * top, 1.05 * top}, kRed, 1.4);
  plot.y_limits(-0.07 * top, 1.08 * top);
  std::string sub = std::format("bandwidth {}, n = {}", graphics::format_value(h, 3), s.size());
  if (kde.boundary()) sub += "; reflected at the red boundary";
  if (bootstrap > 0) sub += std::format("; {:.0f}% bootstrap band", 100 * level);
  plot.title("Kernel density estimate").subtitle(sub).x_label("x").y_label("Density").size(760, 440);
  return plot;
}

double kde_lscv_objective(const std::vector<double>& sample, double bandwidth) {
  const std::size_t n = sample.size();
  if (n < 2) throw std::invalid_argument("kde_lscv_objective: need at least two values");
  if (!(bandwidth > 0) || !std::isfinite(bandwidth)) throw std::invalid_argument("kde_lscv_objective: bandwidth must be positive");
  const double dn = static_cast<double>(n), c = 1 / std::sqrt(2 * std::numbers::pi);
  double square = 0, loo = 0;
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < n; ++j) {
      const double d = sample[i] - sample[j];
      square += c / (std::sqrt(2.0) * bandwidth) * std::exp(-d * d / (4 * bandwidth * bandwidth));
      if (i != j) loo += c / bandwidth * std::exp(-d * d / (2 * bandwidth * bandwidth));
    }
  return square / (dn * dn) - 2 * loo / (dn * (dn - 1));
}

RLayout plot_bandwidths(const std::vector<double>& sample, const std::vector<double>& bandwidths,
                        const std::vector<std::string>& labels) {
  if (bandwidths.empty()) throw std::invalid_argument("plot_bandwidths: no bandwidths");
  if (!labels.empty() && labels.size() != bandwidths.size())
    throw std::invalid_argument("plot_bandwidths: one label per bandwidth");
  const auto label = [&](std::size_t k) {
    return labels.empty() ? std::format("h = {}", graphics::format_value(bandwidths[k], 3))
                          : std::format("{} (h = {})", labels[k], graphics::format_value(bandwidths[k], 3));
  };
  const auto [smin, smax] = std::ranges::minmax(sample);
  const double hmax = std::ranges::max(bandwidths), hmin = std::ranges::min(bandwidths);
  const auto grid = grid_between(smin - 3 * hmax, smax + 3 * hmax, 300);
  auto dens = RPlot::create();
  double top = 0;
  for (std::size_t k = 0; k < bandwidths.size(); ++k) {
    const GaussianKernelDensity kde(sample, bandwidths[k]);
    std::vector<double> f(grid.size());
    for (std::size_t i = 0; i < grid.size(); ++i) f[i] = kde.density(grid[i]);
    top = std::max(top, std::ranges::max(f));
    dens.line(grid, f, label(k), graphics::class_color(k), 2.2);
  }
  dens.rug(sample, -0.06 * top, -0.015 * top, RGBA{17, 24, 39, 0.7});
  dens.y_limits(-0.07 * top, 1.35 * top);
  dens.title("Densities by bandwidth").x_label("x").y_label("Density");
  const auto best = kde_lscv_bandwidth(sample);
  const double from = std::min(hmin, best.bandwidth) / 3, to = std::max(hmax, best.bandwidth) * 3;
  std::vector<double> t, v;
  for (std::size_t i = 0; i < 80; ++i) {
    const double h = std::exp(std::log(from) + (std::log(to) - std::log(from)) * static_cast<double>(i) / 79.0);
    t.push_back(std::log10(h)), v.push_back(kde_lscv_objective(sample, h));
  }
  auto score = RPlot::create();
  score.lines(t, v, kInk, 2.0);
  for (std::size_t k = 0; k < bandwidths.size(); ++k)
    score.points({std::log10(bandwidths[k])}, {kde_lscv_objective(sample, bandwidths[k])}, graphics::class_color(k), 7.0);
  score.points({std::log10(best.bandwidth)}, {kde_lscv_objective(sample, best.bandwidth)}, "LSCV minimum", kInk, 5.0);
  score.title("Least-squares cross-validation")
      .subtitle(std::format("minimum at h = {}{}", graphics::format_value(best.bandwidth, 3),
                            best.at_boundary ? " (search boundary)" : ""))
      .x_label("log10 bandwidth").y_label("LSCV score");
  auto layout = RLayout::create(1, 2);
  layout.add(dens).add(score).size(1150, 450).fit_panels();
  return layout;
}

// ---------------------------------------------------------------- Gaussian processes

namespace {

std::vector<double> numeric_values(const dstruct::DataFrame& data, const std::string& column, const char* who) {
  if (!data.has_column(column)) throw std::invalid_argument(std::string(who) + ": missing column " + column);
  return data.numeric_column(column).values();
}

void require_single_predictor(const GaussianProcessRegression& gp, const char* who) {
  if (gp.predictor_names().size() != 1)
    throw std::invalid_argument(std::string(who) + ": the model must have a single numeric predictor");
}

} // namespace

RLayout plot_gp_samples(const GaussianProcessRegression& gp, const dstruct::DataFrame& data, const std::string& predictor,
                        const std::string& response, std::size_t samples, std::uint64_t seed, std::size_t points) {
  require_single_predictor(gp, "plot_gp_samples");
  if (points < 2) throw std::invalid_argument("plot_gp_samples: need at least two points");
  const auto x = numeric_values(data, predictor, "plot_gp_samples");
  const auto y = numeric_values(data, response, "plot_gp_samples");
  const auto [lo, hi] = std::ranges::minmax(x);
  const double pad = 0.05 * (hi - lo);
  const auto grid = grid_between(lo - pad, hi + pad, points);
  dstruct::DataFrame g;
  g.add_column(predictor, grid);
  std::mt19937_64 rng(seed);
  const double z = random::normal_quantile(0.975);

  const auto prior_cov = gp.prior_covariance(g);
  const std::vector<double> prior_mean(points, gp.response_mean());
  auto prior = RPlot::create();
  std::vector<double> plo(points), phi(points);
  for (std::size_t i = 0; i < points; ++i) {
    const double sd = std::sqrt(prior_cov(i, i));
    plo[i] = prior_mean[i] - z * sd, phi[i] = prior_mean[i] + z * sd;
  }
  prior.ribbon(grid, plo, phi, RGBA{37, 99, 235, 0.15});
  for (const auto& path : mvn_paths(prior_mean, prior_cov, samples, rng)) prior.lines(grid, path, RGBA{37, 99, 235, 0.7}, 1.3);
  prior.lines(grid, prior_mean, kInk, 2.2);
  prior.title("Prior").subtitle(std::format("{} sample paths; 95% band", samples)).x_label(predictor).y_label(response);

  const auto detail = gp.predict_detail(g, 0.95);
  const auto post_cov = gp.predict_covariance(g);
  auto post = RPlot::create();
  post.ribbon(grid, detail.lower, detail.upper, RGBA{37, 99, 235, 0.15});
  for (const auto& path : mvn_paths(detail.fit, post_cov, samples, rng)) post.lines(grid, path, RGBA{37, 99, 235, 0.7}, 1.3);
  post.lines(grid, detail.fit, kInk, 2.2);
  post.points(x, y, kRed, 5.0);
  post.title("Posterior").subtitle(std::format("{} sample paths; 95% band for the latent function", samples))
      .x_label(predictor).y_label(response);
  // Share the vertical range so the paths can be compared.
  double ylo = std::min(std::ranges::min(plo), std::ranges::min(detail.lower));
  double yhi = std::max(std::ranges::max(phi), std::ranges::max(detail.upper));
  for (double v : y) ylo = std::min(ylo, v), yhi = std::max(yhi, v);
  const double ypad = 0.05 * (yhi - ylo);
  prior.y_limits(ylo - ypad, yhi + ypad);
  post.y_limits(ylo - ypad, yhi + ypad);
  auto layout = RLayout::create(1, 2);
  layout.add(prior).add(post).size(1150, 440).fit_panels();
  return layout;
}

RLayout plot_gp_kernel(const GaussianProcessRegression& gp, const dstruct::DataFrame& data, const std::string& predictor) {
  double scale = 1;
  std::string units = "standardized distance";
  std::vector<std::size_t> order(data.nrows());
  std::iota(order.begin(), order.end(), 0);
  if (!predictor.empty()) {
    require_single_predictor(gp, "plot_gp_kernel");
    if (gp.predictor_names().front() != predictor)
      throw std::invalid_argument("plot_gp_kernel: predictor is not the model's predictor");
    scale = gp.feature_scales().front();
    units = std::format("distance in {}", predictor);
    const auto x = numeric_values(data, predictor, "plot_gp_kernel");
    std::ranges::stable_sort(order, [&](auto a, auto b) { return x[a] < x[b]; });
  }
  const double ys2 = gp.response_scale() * gp.response_scale();
  const double signal = gp.signal_variance() * ys2, noise = gp.noise_variance() * ys2;
  const double ell = gp.length_scale() * scale;
  const auto d = grid_between(0, 3.5 * ell, 150);
  std::vector<double> k(d.size());
  for (std::size_t i = 0; i < d.size(); ++i) k[i] = signal * std::exp(-0.5 * (d[i] / ell) * (d[i] / ell));
  auto curve = RPlot::create();
  curve.line(d, k, "latent covariance", kBlue, 2.4);
  curve.points({0.0}, {signal + noise}, "plus noise at distance 0", kRed, 7.0);
  curve.lines({ell, ell}, {0, signal + noise}, kLight, 1.2);
  curve.text(ell, 1.08 * (signal + noise), std::format("length scale {}", graphics::format_value(ell, 3)), kInk, 10);
  curve.y_limits(0, 1.25 * (signal + noise));
  curve.title("Covariance function")
      .subtitle(std::format("signal variance {}, noise variance {}", graphics::format_value(signal, 3),
                            graphics::format_value(noise, 3)))
      .x_label(units).y_label("Covariance");
  const auto sorted = data.take_rows(order);
  const auto prior = gp.prior_covariance(sorted);
  std::vector<std::vector<double>> cells(prior.rows(), std::vector<double>(prior.cols()));
  for (std::size_t i = 0; i < prior.rows(); ++i)
    for (std::size_t j = 0; j < prior.cols(); ++j) cells[i][j] = prior(i, j);
  // Label about six rows with their predictor value (or row number), the rest blank.
  std::vector<std::string> labels(prior.rows());
  const std::size_t step = std::max<std::size_t>(1, prior.rows() / 6);
  const auto sorted_x = predictor.empty() ? std::vector<double>{} : numeric_values(sorted, predictor, "plot_gp_kernel");
  for (std::size_t i = 0; i < labels.size(); i += step)
    labels[i] = predictor.empty() ? std::to_string(order[i] + 1) : graphics::format_value(sorted_x[i], 2);
  auto heat = RPlot::create();
  graphics::add_heatmap(heat, cells, {.row_labels = labels, .col_labels = labels,
                                      .scale = graphics::ColorScale::sequential(0, signal),
                                      .font_size = 10, .color_bar_label = "covariance",
                                      .cell_border = RGBA{255, 255, 255, 0}});
  heat.title("Prior covariance of the training rows")
      .subtitle(predictor.empty() ? "rows in data order, first at the top left"
                                  : std::format("rows sorted by {}, smallest at the top left", predictor))
      .x_label(predictor.empty() ? "row" : predictor).y_label(predictor.empty() ? "row" : predictor);
  auto layout = RLayout::create(1, 2);
  layout.add(curve).add(heat).size(1150, 470).fit_panels();
  return layout;
}

RPlot plot_gp_likelihood(const GaussianProcessRegression& gp) {
  if (!gp.length_scale_was_selected() || !gp.noise_ratio_was_selected())
    throw std::invalid_argument("plot_gp_likelihood: both hyperparameters must be selected by grid search");
  const auto table = gp.hyperparameter_search();
  const auto ls = table.numeric_column("length_scale").values();
  const auto nr = table.numeric_column("noise_ratio").values();
  const auto ll = table.numeric_column("log_likelihood_original").values();
  const std::set<double> lset(ls.begin(), ls.end()), nset(nr.begin(), nr.end());
  const std::vector<double> lv(lset.begin(), lset.end()), nv(nset.begin(), nset.end());
  if (lv.size() < 2 || nv.size() < 2) throw std::invalid_argument("plot_gp_likelihood: the grid needs two values of each");
  double best = -std::numeric_limits<double>::infinity();
  for (double v : ll)
    if (std::isfinite(v)) best = std::max(best, v);
  std::vector<std::vector<double>> z(lv.size(), std::vector<double>(nv.size(), kNaN));
  for (std::size_t r = 0; r < ls.size(); ++r) {
    const auto i = static_cast<std::size_t>(std::ranges::lower_bound(lv, ls[r]) - lv.begin());
    const auto j = static_cast<std::size_t>(std::ranges::lower_bound(nv, nr[r]) - nv.begin());
    z[i][j] = std::isfinite(ll[r]) ? std::max(ll[r] - best, -100.0) : kNaN;
  }
  std::vector<double> lx, ny;
  for (double v : lv) lx.push_back(std::log10(v));
  for (double v : nv) ny.push_back(std::log10(v));
  auto plot = RPlot::create();
  graphics::add_filled_contours(plot, lx, ny, z,
                                {.levels = {-100, -20, -10, -5, -3, -2, -1, -0.5, 0.001},
                                 .scale = graphics::ColorScale::sequential(-20, 0), .color_bar = true,
                                 .color_bar_label = "below max"});
  plot.points({std::log10(gp.length_scale())}, {std::log10(gp.noise_ratio())}, kRed, 8.0);
  plot.title("Log marginal likelihood")
      .subtitle(std::format("red: selected length scale {}, noise ratio {}", graphics::format_value(gp.length_scale(), 3),
                            graphics::format_value(gp.noise_ratio(), 3)))
      .x_label("log10 length scale (standardized)").y_label("log10 noise / signal variance").size(720, 520);
  return plot;
}

} // namespace datamunge::stats
