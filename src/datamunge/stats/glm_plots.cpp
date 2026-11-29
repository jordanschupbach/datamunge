/// @file glm_plots.cpp
/// @brief Figures for generalized linear, count, ordinal, multinomial, beta, Dirichlet, Tweedie and GEE fits.

#include <datamunge/stats/glm_plots.hpp>

#include "model_plot_helpers.hpp"

#include <datamunge/plot/class_regions.hpp>
#include <datamunge/plot/heatmap.hpp>
#include <datamunge/plot/palette.hpp>
#include <datamunge/random/distributions.hpp>
#include <datamunge/stats/lowess.hpp>
#include <datamunge/stats/profile_likelihood.hpp>

#include <algorithm>
#include <cmath>
#include <format>
#include <numbers>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>

namespace datamunge::stats {
namespace {

using namespace plot_detail;
using linalg::DenseMatrix;

/// @brief Uniform value in (0, 1) from a 64-bit Mersenne twister (portable across standard libraries).
double uniform01(std::mt19937_64& rng) {
  return (static_cast<double>(rng() >> 11) + 0.5) * 0x1.0p-53;
}

/// @brief Type-7 quantile of a sorted sample.
double sorted_quantile(const std::vector<double>& s, double p) {
  if (s.empty()) return kNaN;
  const double h = p * static_cast<double>(s.size() - 1);
  const auto lo = static_cast<std::size_t>(std::floor(h));
  const auto hi = std::min(lo + 1, s.size() - 1);
  return s[lo] + (h - static_cast<double>(lo)) * (s[hi] - s[lo]);
}

/// @brief Indices of @p v in increasing order of value.
std::vector<std::size_t> order_of(const std::vector<double>& v) {
  std::vector<std::size_t> idx(v.size());
  std::iota(idx.begin(), idx.end(), std::size_t{0});
  std::ranges::stable_sort(idx, [&](auto a, auto b) { return v[a] < v[b]; });
  return idx;
}

/// @brief Splits n sorted positions into @p groups contiguous groups of near-equal size.
std::vector<std::pair<std::size_t, std::size_t>> equal_groups(std::size_t n, std::size_t groups) {
  std::vector<std::pair<std::size_t, std::size_t>> out;
  for (std::size_t g = 0; g < groups; ++g) out.emplace_back(g * n / groups, (g + 1) * n / groups);
  return out;
}

/// @brief Draws a normal QQ plot of @p values with the identity line.
RPlot normal_qq(const std::vector<double>& values, const std::string& title) {
  auto s = values;
  std::ranges::sort(s);
  const double n = static_cast<double>(s.size());
  std::vector<double> q(s.size());
  for (std::size_t i = 0; i < s.size(); ++i) q[i] = random::normal_quantile((static_cast<double>(i) + 0.5) / n);
  auto p = RPlot::create();
  p.points(q, s, kPoint, 4.0).abline(0.0, 1.0, kRed, 1.5);
  p.title(title).x_label("Normal quantile").y_label("Residual");
  return p;
}

/// @brief Log-scale ticks between 10^lo and 10^hi, at 1, 2 and 5 times powers of ten.
std::pair<std::vector<double>, std::vector<std::string>> log_ticks(double lo, double hi) {
  std::vector<double> at;
  std::vector<std::string> labels;
  const auto add = [&](std::initializer_list<double> mult) {
    at.clear(), labels.clear();
    for (int e = static_cast<int>(std::floor(lo)) - 1; e <= static_cast<int>(std::ceil(hi)) + 1; ++e)
      for (double m : mult) {
        const double v = m * std::pow(10.0, e), l = std::log10(v);
        if (l >= lo - 1e-9 && l <= hi + 1e-9) at.push_back(l), labels.push_back(std::format("{:g}", v));
      }
  };
  add({1, 2, 5});
  if (at.size() > 9) add({1});
  if (at.size() > 9) {
    const std::size_t step = (at.size() + 6) / 7;
    std::vector<double> a2;
    std::vector<std::string> l2;
    for (std::size_t i = 0; i < at.size(); i += step) a2.push_back(at[i]), l2.push_back(std::format("1e{:.0f}", at[i]));
    at = a2, labels = l2;
  }
  if (at.size() < 3) add({1, 2, 3, 4, 5, 6, 7, 8, 9});
  if (at.size() < 3) {
    at = graphics::pretty_ticks(lo, hi, 4);
    labels.clear();
    for (double l : at) labels.push_back(graphics::format_value(std::pow(10.0, l), 2));
  }
  return {at, labels};
}

/// @brief Column means of a matrix.
std::vector<double> column_means(const DenseMatrix<double>& m) {
  std::vector<double> out(m.cols(), 0.0);
  for (std::size_t i = 0; i < m.rows(); ++i)
    for (std::size_t j = 0; j < m.cols(); ++j) out[j] += m(i, j);
  for (double& v : out) v /= std::max<double>(1.0, static_cast<double>(m.rows()));
  return out;
}

/// @brief A box around two columns, padded by 5%.
std::array<double, 4> padded_box(const DenseMatrix<double>& m, std::size_t a, std::size_t b) {
  double x0 = m(0, a), x1 = x0, y0 = m(0, b), y1 = y0;
  for (std::size_t i = 0; i < m.rows(); ++i)
    x0 = std::min(x0, m(i, a)), x1 = std::max(x1, m(i, a)), y0 = std::min(y0, m(i, b)), y1 = std::max(y1, m(i, b));
  const double px = 0.05 * std::max(x1 - x0, 1e-9), py = 0.05 * std::max(y1 - y0, 1e-9);
  return {x0 - px, x1 + px, y0 - py, y1 + py};
}

/// @brief Logistic regression by Newton–Raphson.
/// @return {coefficients, covariance}.
/// @throws std::invalid_argument If the fit separates or does not converge.
std::pair<std::vector<double>, Rows> logistic_fit(const Rows& x, const std::vector<double>& y,
                                                  const std::vector<double>& weights, const char* who) {
  const std::size_t p = x.empty() ? 0 : x[0].size();
  std::vector<double> b(p, 0.0);
  for (int it = 0; it < 60; ++it) {
    Rows info(p, std::vector<double>(p, 0.0));
    std::vector<double> score(p, 0.0);
    for (std::size_t i = 0; i < x.size(); ++i) {
      double eta = 0;
      for (std::size_t j = 0; j < p; ++j) eta += x[i][j] * b[j];
      const double c = weights.empty() ? 1.0 : weights[i];
      const double mu = 1.0 / (1.0 + std::exp(-eta)), w = c * mu * (1 - mu);
      for (std::size_t j = 0; j < p; ++j) {
        score[j] += c * x[i][j] * (y[i] - mu);
        for (std::size_t k = 0; k < p; ++k) info[j][k] += w * x[i][j] * x[i][k];
      }
    }
    const auto inv = inverse(info, who);
    double step = 0;
    for (std::size_t j = 0; j < p; ++j) {
      double d = 0;
      for (std::size_t k = 0; k < p; ++k) d += inv[j][k] * score[k];
      b[j] += d, step = std::max(step, std::abs(d));
    }
    for (double v : b)
      if (!std::isfinite(v) || std::abs(v) > 50) throw std::invalid_argument(std::string(who) + ": a split is separated");
    if (step < 1e-10) return {b, inv};
  }
  throw std::invalid_argument(std::string(who) + ": a split did not converge (separation?)");
}

/// @brief Adds points unless there are none (RPlot rejects empty series).
void some_points(RPlot& p, const std::vector<double>& x, const std::vector<double>& y, RGBA c, double size) {
  if (!x.empty()) p.points(x, y, c, size);
}

/// @brief Draws observations coloured by class, with a legend.
void class_points(RPlot& plot, const std::vector<double>& x, const std::vector<double>& y,
                  const std::vector<std::size_t>& labels, const std::vector<std::string>& classes,
                  bool legend = true) {
  std::vector<RGBA> colors;
  for (std::size_t c = 0; c < classes.size(); ++c) {
    std::vector<double> px, py;
    for (std::size_t i = 0; i < labels.size(); ++i)
      if (labels[i] == c) px.push_back(x[i]), py.push_back(y[i]);
    some_points(plot, px, py, RGBA{17, 24, 39}, 7.0);
    some_points(plot, px, py, graphics::class_color(c), 5.0);
    colors.push_back(graphics::class_color(c));
  }
  if (legend) plot.legend(classes, colors);
}

/// @brief Region fills, one per class.
std::vector<graphics::RGB> region_fills(std::size_t k) {
  std::vector<graphics::RGB> fills;
  for (std::size_t c = 0; c < k; ++c) fills.push_back(graphics::tint(graphics::class_color(c), 0.75));
  return fills;
}

/// @brief Checks that @p x is a numeric predictor of a fitted design.
void require_numeric_predictor(const DesignInfo& info, const std::string& x, const char* who) {
  const auto preds = predictor_columns(info);
  if (std::ranges::find(preds, x) == preds.end())
    throw std::invalid_argument(std::string(who) + ": " + x + " is not a predictor of the fit");
  if (info.categorical_levels.contains(x))
    throw std::invalid_argument(std::string(who) + ": " + x + " is categorical");
}

/// @brief The values of a numeric column at the given rows.
std::vector<double> column_at(const dstruct::DataFrame& data, const std::string& col,
                              const std::vector<std::size_t>& rows) {
  const auto v = data.get_column(col).values();
  std::vector<double> out;
  out.reserve(rows.size());
  for (auto r : rows) out.push_back(v[r]);
  return out;
}

/// @brief NB2 probability of count k with mean mu and overdispersion alpha.
double nb_pmf(std::size_t k, double mu, double alpha) {
  if (alpha <= 0) return random::poisson_pdf(k, mu);
  const double r = 1.0 / alpha, kk = static_cast<double>(k);
  return std::exp(std::lgamma(kk + r) - std::lgamma(r) - std::lgamma(kk + 1) + r * std::log(r / (r + mu)) +
                  kk * std::log(mu / (r + mu)));
}

/// @brief Dunn–Smyth residual for one row of a GLM.
std::pair<double, double> glm_cdf(GLMFamily family, double y, double mu, double w, double phi) {
  switch (family) {
    case GLMFamily::Binomial: {
      const double m = std::round(w);
      if (std::abs(w - m) > 1e-8 || m < 1)
        throw std::invalid_argument("randomized_quantile_residuals: binomial prior weights must be whole numbers of trials");
      const auto n = static_cast<std::size_t>(m);
      const auto k = static_cast<std::size_t>(std::llround(y * m));
      const double hi = random::binomial_cdf(k, n, mu);
      return {k > 0 ? random::binomial_cdf(k - 1, n, mu) : 0.0, hi};
    }
    case GLMFamily::Poisson: {
      const auto k = static_cast<std::size_t>(std::max(0.0, std::round(y)));
      return {k > 0 ? random::poisson_cdf(k - 1, mu) : 0.0, random::poisson_cdf(k, mu)};
    }
    case GLMFamily::Gamma: {
      const double shape = w / phi, scale = mu * phi / w;
      const double p = random::gamma_cdf(y, shape, scale);
      return {p, p};
    }
    case GLMFamily::Gaussian:
    default: {
      const double p = random::normal_cdf(y, mu, std::sqrt(phi / w));
      return {p, p};
    }
  }
}

} // namespace

// ---------------------------------------------------------------- binned residuals

BinnedResiduals binned_residuals(const std::vector<double>& fitted, const std::vector<double>& observed,
                                 std::size_t bins, const std::vector<double>& variance) {
  const std::size_t n = fitted.size();
  if (n == 0 || observed.size() != n || (!variance.empty() && variance.size() != n))
    throw std::invalid_argument("binned_residuals: sizes differ or are empty");
  for (std::size_t i = 0; i < n; ++i)
    if (!std::isfinite(fitted[i]) || !std::isfinite(observed[i]))
      throw std::invalid_argument("binned_residuals: values must be finite");
  for (double v : variance)
    if (!(v >= 0)) throw std::invalid_argument("binned_residuals: variances must be nonnegative");
  if (bins == 0) bins = std::max<std::size_t>(1, static_cast<std::size_t>(std::floor(std::sqrt(static_cast<double>(n)))));
  if (bins > n) throw std::invalid_argument("binned_residuals: more bins than observations");
  const auto idx = order_of(fitted);
  BinnedResiduals b;
  for (auto [lo, hi] : equal_groups(n, bins)) {
    double sf = 0, sr = 0, sv = 0;
    for (std::size_t k = lo; k < hi; ++k) {
      const std::size_t i = idx[k];
      sf += fitted[i], sr += observed[i] - fitted[i];
      sv += variance.empty() ? std::clamp(fitted[i], 0.0, 1.0) * (1 - std::clamp(fitted[i], 0.0, 1.0)) : variance[i];
    }
    const double m = static_cast<double>(hi - lo);
    b.fitted.push_back(sf / m), b.residual.push_back(sr / m), b.bound.push_back(2 * std::sqrt(sv) / m);
    b.size.push_back(hi - lo);
  }
  return b;
}

RPlot plot_binned_residuals(const BinnedResiduals& b) {
  if (b.fitted.empty()) throw std::invalid_argument("plot_binned_residuals: no bins");
  auto p = RPlot::create();
  std::vector<double> neg;
  for (double v : b.bound) neg.push_back(-v);
  p.lines(b.fitted, b.bound, kGrey, 1.5).lines(b.fitted, neg, kGrey, 1.5).abline_h(0.0, kLight, 1.0);
  std::vector<double> ix, iy, ox, oy;
  for (std::size_t i = 0; i < b.fitted.size(); ++i)
    (std::abs(b.residual[i]) > b.bound[i] ? ox : ix).push_back(b.fitted[i]),
        (std::abs(b.residual[i]) > b.bound[i] ? oy : iy).push_back(b.residual[i]);
  some_points(p, ix, iy, kBlue, 6.0);
  some_points(p, ox, oy, kRed, 6.0);
  const double share = 100.0 * static_cast<double>(b.fitted.size() - ox.size()) / static_cast<double>(b.fitted.size());
  p.title("Binned residuals")
      .subtitle(std::format("{} bins; {:.0f}% inside ±2 SE (about 95% expected)", b.fitted.size(), share))
      .x_label("Mean fitted value in bin")
      .y_label("Mean residual");
  return p;
}

RPlot plot_binned_residuals(const GLM& fit, std::size_t bins) {
  const auto& mu = fit.fitted_values();
  const auto w = fit.prior_weights();
  std::vector<double> v(mu.size());
  for (std::size_t i = 0; i < v.size(); ++i) {
    const double m = mu[i];
    const double vf = fit.family() == GLMFamily::Binomial ? m * (1 - m)
                      : fit.family() == GLMFamily::Poisson ? m
                      : fit.family() == GLMFamily::Gamma   ? m * m
                                                           : 1.0;
    v[i] = fit.dispersion() * vf / w[i];
  }
  return plot_binned_residuals(binned_residuals(mu, fit.response(), bins, v));
}

// ---------------------------------------------------------------- randomized quantile residuals

std::vector<double> randomized_quantile_residuals(const std::vector<double>& cdf_below,
                                                  const std::vector<double>& cdf_at, std::uint64_t seed) {
  if (cdf_below.size() != cdf_at.size()) throw std::invalid_argument("randomized_quantile_residuals: sizes differ");
  std::mt19937_64 rng(seed);
  std::vector<double> out(cdf_at.size());
  for (std::size_t i = 0; i < out.size(); ++i) {
    const double a = cdf_below[i], b = cdf_at[i];
    if (!(a >= 0 && b <= 1 && a <= b + 1e-12))
      throw std::invalid_argument("randomized_quantile_residuals: need 0 <= F(y-) <= F(y) <= 1");
    const double u = a < b ? a + (b - a) * uniform01(rng) : a;
    const double uu = std::clamp(u, 1e-300, 1.0 - 1e-16);
    out[i] = std::clamp(random::normal_quantile(uu), -8.0, 8.0);
  }
  return out;
}

std::vector<double> randomized_quantile_residuals(const GLM& fit, std::uint64_t seed) {
  const auto& y = fit.response();
  const auto& mu = fit.fitted_values();
  const auto w = fit.prior_weights();
  std::vector<double> lo(y.size()), hi(y.size());
  for (std::size_t i = 0; i < y.size(); ++i)
    std::tie(lo[i], hi[i]) = glm_cdf(fit.family(), y[i], mu[i], w[i], fit.dispersion());
  return randomized_quantile_residuals(lo, hi, seed);
}

RLayout plot_quantile_residuals(const std::vector<double>& fitted, const std::vector<double>& residuals) {
  if (fitted.size() != residuals.size() || fitted.size() < 3)
    throw std::invalid_argument("plot_quantile_residuals: need at least three matching values");
  auto a = RPlot::create();
  a.points(fitted, residuals, kPoint, 4.0).abline_h(0.0, kGrey, 1.0).abline_h(2.0, kLight, 1.0).abline_h(-2.0, kLight, 1.0);
  if (fitted.size() >= 4) {
    const auto s = lowess(fitted, residuals);
    a.lines(s.x, s.y, kRed, 2.0);
  }
  a.title("Quantile residuals vs fitted").x_label("Fitted value").y_label("Quantile residual");
  auto b = normal_qq(residuals, "Normal QQ of quantile residuals");
  auto layout = RLayout::create(1, 2);
  layout.add(a).add(b).size(1100, 460).fit_panels();
  return layout;
}

// ---------------------------------------------------------------- half-normal envelope

HalfNormalEnvelope half_normal_envelope(const std::vector<double>& residuals,
                                        const std::function<std::vector<double>(std::size_t)>& simulate,
                                        std::size_t simulations, double level) {
  const std::size_t n = residuals.size();
  if (n == 0) throw std::invalid_argument("half_normal_envelope: no residuals");
  if (simulations < 19) throw std::invalid_argument("half_normal_envelope: need at least 19 simulations");
  if (!(level > 0 && level < 1)) throw std::invalid_argument("half_normal_envelope: level must be in (0, 1)");
  HalfNormalEnvelope e;
  e.level = level;
  std::vector<double> a(n);
  for (std::size_t i = 0; i < n; ++i) a[i] = std::abs(residuals[i]);
  e.order = order_of(a);
  for (auto i : e.order) e.observed.push_back(a[i]);
  const double nn = static_cast<double>(n);
  for (std::size_t i = 1; i <= n; ++i)
    e.quantile.push_back(random::normal_quantile((static_cast<double>(i) + nn - 0.125) / (2 * nn + 0.5)));
  std::vector<std::vector<double>> by_rank(n);
  for (std::size_t s = 0; s < simulations; ++s) {
    auto r = simulate(s);
    if (r.size() != n) throw std::invalid_argument("half_normal_envelope: a simulation returned the wrong number of residuals");
    for (double& v : r) v = std::abs(v);
    std::ranges::sort(r);
    for (std::size_t i = 0; i < n; ++i) by_rank[i].push_back(r[i]);
  }
  for (auto& v : by_rank) {
    std::ranges::sort(v);
    e.lower.push_back(sorted_quantile(v, (1 - level) / 2));
    e.median.push_back(sorted_quantile(v, 0.5));
    e.upper.push_back(sorted_quantile(v, (1 + level) / 2));
  }
  return e;
}

HalfNormalEnvelope half_normal_envelope(const GLM& fit, const dstruct::DataFrame& data, std::size_t simulations,
                                        std::uint64_t seed) {
  const std::string response = fit.design().response_name;
  if (response.empty() || !data.has_column(response))
    throw std::invalid_argument("half_normal_envelope: response column not found in data");
  const auto& rows = fit.kept_rows();
  const auto stored = column_at(data, response, rows);
  const auto& y = fit.response();
  const auto& mu = fit.fitted_values();
  const auto w = fit.prior_weights();
  bool grouped = false;
  for (std::size_t i = 0; i < y.size(); ++i) grouped = grouped || std::abs(stored[i] - y[i]) > 1e-9 * (1 + std::abs(y[i]));
  const double phi = fit.dispersion();
  std::mt19937_64 rng(seed);
  auto copy = data;
  const auto simulate = [&](std::size_t) {
    for (std::size_t i = 0; i < rows.size(); ++i) {
      double v = 0;
      switch (fit.family()) {
        case GLMFamily::Binomial:
          v = grouped ? static_cast<double>(std::binomial_distribution<long>(std::lround(w[i]), mu[i])(rng))
                      : (uniform01(rng) < mu[i] ? 1.0 : 0.0);
          break;
        case GLMFamily::Poisson:
          v = static_cast<double>(std::poisson_distribution<long>(mu[i])(rng));
          break;
        case GLMFamily::Gamma:
          v = std::gamma_distribution<double>(w[i] / phi, mu[i] * phi / w[i])(rng);
          break;
        default:
          v = std::normal_distribution<double>(mu[i], std::sqrt(phi / w[i]))(rng);
      }
      copy.set_value(response, rows[i], v);
    }
    const GLM refit(copy, fit.formula_text(), fit.options());
    return refit.standardized_residuals();
  };
  return half_normal_envelope(fit.standardized_residuals(), simulate, simulations);
}

RPlot plot_half_normal(const HalfNormalEnvelope& e, const std::vector<std::string>& labels) {
  if (e.observed.empty()) throw std::invalid_argument("plot_half_normal: empty envelope");
  auto p = RPlot::create();
  p.ribbon(e.quantile, e.lower, e.upper, RGBA{37, 99, 235, 0.15});
  p.lines(e.quantile, e.lower, kLight, 1.2).lines(e.quantile, e.upper, kLight, 1.2).lines(e.quantile, e.median, kGrey, 1.2);
  std::vector<double> ix, iy, ox, oy;
  std::vector<std::size_t> out;
  for (std::size_t i = 0; i < e.observed.size(); ++i) {
    const bool outside = e.observed[i] > e.upper[i] || e.observed[i] < e.lower[i];
    (outside ? ox : ix).push_back(e.quantile[i]), (outside ? oy : iy).push_back(e.observed[i]);
    if (outside) out.push_back(i);
  }
  some_points(p, ix, iy, kBlue, 4.5);
  some_points(p, ox, oy, kRed, 5.5);
  if (!labels.empty()) {
    const double dx = label_offset(e.quantile);
    std::ranges::sort(out, [&](auto a, auto b) { return e.observed[a] > e.observed[b]; });
    if (out.size() > 5) out.resize(5);
    for (auto i : out)
      if (e.order[i] < labels.size()) p.text(e.quantile[i] - dx, e.observed[i], labels[e.order[i]], kInk, 10);
  }
  const std::size_t outside = ox.size();
  p.title("Half-normal plot")
      .subtitle(std::format("{:.0f}% simulated envelope; {} of {} points outside", 100 * e.level, outside,
                            e.observed.size()))
      .x_label("Half-normal quantile")
      .y_label("|Residual|");
  return p;
}

// ---------------------------------------------------------------- fitted probabilities

RPlot plot_logistic_curve(const GLM& fit, const dstruct::DataFrame& data, const std::string& x, double level) {
  if (fit.family() != GLMFamily::Binomial) throw std::invalid_argument("plot_logistic_curve: fit is not binomial");
  require_numeric_predictor(fit.design(), x, "plot_logistic_curve");
  const auto xs = column_at(data, x, fit.kept_rows());
  const auto [lo, hi] = std::ranges::minmax(xs);
  const auto grid_x = linspace(lo, hi, 101);
  std::vector<Setting> settings;
  for (double v : grid_x) settings.push_back({{x, v}});
  auto [grid, groups] = reference_grid(data, fit.design(), settings);
  const auto pred = fit.predict(grid, GLMPredictionInterval::Confidence, level);
  std::vector<double> f(grid_x.size(), 0), l(grid_x.size(), 0), u(grid_x.size(), 0), c(grid_x.size(), 0);
  for (std::size_t r = 0; r < groups.size(); ++r) {
    const auto g = std::stoul(groups[r]);
    f[g] += pred.fit[r], l[g] += pred.lower[r], u[g] += pred.upper[r], c[g] += 1;
  }
  for (std::size_t g = 0; g < f.size(); ++g) f[g] /= c[g], l[g] /= c[g], u[g] /= c[g];
  auto p = RPlot::create();
  p.ribbon(grid_x, l, u, RGBA{37, 99, 235, 0.18});
  p.lines(grid_x, f, kBlue, 2.5);
  const auto& y = fit.response();
  p.points(xs, y, RGBA{17, 24, 39, 0.35}, 4.0);
  // binned observed proportions
  const std::size_t bins = std::clamp<std::size_t>(xs.size() / 8, 2, 10);
  const auto idx = order_of(xs);
  std::vector<double> bx, by;
  for (auto [a, b] : equal_groups(xs.size(), bins)) {
    if (a == b) continue;
    double sx = 0, sy = 0;
    for (std::size_t k = a; k < b; ++k) sx += xs[idx[k]], sy += y[idx[k]];
    bx.push_back(sx / static_cast<double>(b - a)), by.push_back(sy / static_cast<double>(b - a));
  }
  p.points(bx, by, kRed, 7.0);
  p.legend({"fitted probability", "observed", "binned proportion"}, {kBlue, RGBA{17, 24, 39, 0.5}, kRed});
  p.y_limits(-0.04, 1.04);
  p.title("Fitted probability")
      .subtitle(std::format("{:.0f}% confidence band; other predictors at their means", 100 * level))
      .x_label(x)
      .y_label("Probability");
  return p;
}

RPlot plot_logistic_surface(const GLM& fit, const dstruct::DataFrame& data, const std::string& x,
                            const std::string& y, std::size_t resolution) {
  if (fit.family() != GLMFamily::Binomial) throw std::invalid_argument("plot_logistic_surface: fit is not binomial");
  require_numeric_predictor(fit.design(), x, "plot_logistic_surface");
  require_numeric_predictor(fit.design(), y, "plot_logistic_surface");
  if (x == y) throw std::invalid_argument("plot_logistic_surface: x and y must differ");
  const auto px = column_at(data, x, fit.kept_rows()), py = column_at(data, y, fit.kept_rows());
  const auto [x0, x1] = std::ranges::minmax(px);
  const auto [y0, y1] = std::ranges::minmax(py);
  const double dx = 0.05 * std::max(x1 - x0, 1e-9), dy = 0.05 * std::max(y1 - y0, 1e-9);
  const std::size_t n = std::max<std::size_t>(resolution, 8);
  const auto gx = linspace(x0 - dx, x1 + dx, n), gy = linspace(y0 - dy, y1 + dy, n);
  std::vector<Setting> settings;
  for (double a : gx)
    for (double b : gy) settings.push_back({{x, a}, {y, b}});
  auto [grid, groups] = reference_grid(data, fit.design(), settings);
  const auto pred = fit.predict(grid);
  std::vector<double> sum(settings.size(), 0), cnt(settings.size(), 0);
  for (std::size_t r = 0; r < groups.size(); ++r) {
    const auto g = std::stoul(groups[r]);
    sum[g] += pred[r], cnt[g] += 1;
  }
  std::vector<std::vector<double>> z(n, std::vector<double>(n)), zt(n, std::vector<double>(n));
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < n; ++j) z[i][j] = sum[i * n + j] / cnt[i * n + j], zt[j][i] = z[i][j];
  auto p = RPlot::create();
  graphics::add_filled_contours(p, gx, gy, z,
                                {.levels = {0, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1},
                                 .scale = graphics::ColorScale::diverging(0, 1, 0.5),
                                 .draw_lines = false,
                                 .color_bar = true,
                                 .color_bar_label = "P(y = 1)"});
  p.contour(gx, gy, zt, 0.5, kInk, 2.0);
  const auto& resp = fit.response();
  std::vector<std::size_t> cls;
  for (double v : resp) cls.push_back(v >= 0.5 ? 1 : 0);
  class_points(p, px, py, cls, {"y = 0", "y = 1"}, false);
  p.title("Fitted probability surface")
      .subtitle("black line: P = 0.5; points: observed y = 0 (blue) and y = 1 (red)")
      .x_label(x)
      .y_label(y);
  return p;
}

// ---------------------------------------------------------------- odds ratios

CoefficientSet coefficient_set(const GLM& fit, std::string model, double level, bool intercept) {
  if (!(level > 0 && level < 1)) throw std::invalid_argument("coefficient_set: level must be in (0, 1)");
  CoefficientSet s{std::move(model), {}};
  const auto ci = fit.confidence_intervals(level);
  const auto& names = fit.coefficient_names();
  for (std::size_t j = 0; j < names.size(); ++j) {
    if (!intercept && names[j] == "(Intercept)") continue;
    s.terms.push_back({names[j], fit.coefficients()[j], ci[j].lower, ci[j].upper});
  }
  return s;
}

CoefficientSet coefficient_set(const FirthLogisticResult& fit, const std::vector<std::string>& names,
                               std::string model, bool intercept) {
  if (names.size() != fit.coefficients.size()) throw std::invalid_argument("coefficient_set: one name per coefficient");
  if (fit.intervals.size() != fit.coefficients.size())
    throw std::invalid_argument("coefficient_set: the Firth fit has no profile intervals");
  CoefficientSet s{std::move(model), {}};
  for (std::size_t j = 0; j < names.size(); ++j) {
    if (!intercept && names[j] == "(Intercept)") continue;
    s.terms.push_back({names[j], fit.coefficients[j], fit.intervals[j].lower.value, fit.intervals[j].upper.value});
  }
  return s;
}

CoefficientSet coefficient_set(const ConditionalLogisticResult& fit, const std::vector<std::string>& names,
                               std::string model, double level) {
  if (names.size() != fit.coefficients.size()) throw std::invalid_argument("coefficient_set: one name per coefficient");
  if (fit.covariance.rows() != fit.coefficients.size())
    throw std::invalid_argument("coefficient_set: the conditional fit has no covariance");
  if (!(level > 0 && level < 1)) throw std::invalid_argument("coefficient_set: level must be in (0, 1)");
  const double z = random::normal_quantile(0.5 + level / 2);
  CoefficientSet s{std::move(model), {}};
  for (std::size_t j = 0; j < names.size(); ++j) {
    const double se = std::sqrt(fit.covariance(j, j));
    s.terms.push_back({names[j], fit.coefficients[j], fit.coefficients[j] - z * se, fit.coefficients[j] + z * se});
  }
  return s;
}

RPlot plot_odds_ratios(const std::vector<CoefficientSet>& models, const std::string& x_label) {
  const double cap = 10 * std::numbers::ln10;  // ratios beyond 10^±10 are cut at the edge
  auto clipped = models;
  bool cut = false;
  for (auto& m : clipped)
    for (auto& t : m.terms)
      for (double* v : {&t.lower, &t.upper, &t.estimate})
        if (!(std::abs(*v) <= cap)) *v = std::isnan(*v) ? *v : std::clamp(*v, -cap, cap), cut = true;
  auto p = plot_coefficients(clipped);
  double lo = 0, hi = 0;
  for (const auto& m : clipped)
    for (const auto& t : m.terms)
      for (double v : {t.lower, t.upper, t.estimate})
        if (std::isfinite(v)) lo = std::min(lo, v), hi = std::max(hi, v);
  const double pad = 0.06 * std::max(hi - lo, 0.1);
  lo -= pad, hi += pad;
  const double l10 = lo / std::numbers::ln10, h10 = hi / std::numbers::ln10;
  auto [at, labels] = log_ticks(l10, h10);
  for (double& v : at) v *= std::numbers::ln10;
  p.x_ticks(at, labels).x_limits(lo, hi);
  p.title("Odds ratios").x_label(x_label);
  if (cut) p.subtitle("values beyond 1e-10 or 1e10 are cut at the axis edge");
  return p;
}

// ---------------------------------------------------------------- count models

CountProbability poisson_probabilities(std::vector<double> mean) {
  return [mean = std::move(mean)](std::size_t i, std::size_t k) {
    return random::poisson_pdf(k, mean.at(i));
  };
}

CountProbability negative_binomial_probabilities(std::vector<double> mean, double alpha) {
  if (!(alpha >= 0)) throw std::invalid_argument("negative_binomial_probabilities: alpha must be nonnegative");
  return [mean = std::move(mean), alpha](std::size_t i, std::size_t k) { return nb_pmf(k, mean.at(i), alpha); };
}

CountProbability zero_augmented_probabilities(const ZeroAugmentedCountResult& fit) {
  const auto mean = fit.fitted.count_mean;
  const auto pi = fit.fitted.zero_component_probability;
  const double alpha = fit.dispersion;
  const bool hurdle = fit.model == ZeroAugmentedCountModel::Hurdle;
  return [mean, pi, alpha, hurdle](std::size_t i, std::size_t k) {
    const double f = nb_pmf(k, mean.at(i), alpha), p = pi.at(i);
    if (hurdle) return k == 0 ? p : (1 - p) * f / std::max(1e-300, 1 - nb_pmf(0, mean[i], alpha));
    return k == 0 ? p + (1 - p) * f : (1 - p) * f;
  };
}

Rootogram rootogram(const std::vector<std::size_t>& counts, const CountProbability& probability, std::string model,
                    std::size_t max_count) {
  if (counts.empty()) throw std::invalid_argument("rootogram: no counts");
  if (max_count == 0) max_count = std::ranges::max(counts);
  Rootogram r{std::move(model), {}, std::vector<double>(max_count + 1, 0.0), std::vector<double>(max_count + 1, 0.0)};
  for (std::size_t k = 0; k <= max_count; ++k) r.count.push_back(static_cast<double>(k));
  for (std::size_t i = 0; i < counts.size(); ++i) {
    if (counts[i] <= max_count) r.observed[counts[i]] += 1;
    for (std::size_t k = 0; k <= max_count; ++k) r.expected[k] += probability(i, k);
  }
  return r;
}

RPlot plot_rootogram(const Rootogram& r) {
  if (r.count.empty()) throw std::invalid_argument("plot_rootogram: empty rootogram");
  auto p = RPlot::create();
  std::vector<double> left, bottom, right, top, se;
  for (std::size_t k = 0; k < r.count.size(); ++k) {
    const double e = std::sqrt(r.expected[k]), o = std::sqrt(r.observed[k]);
    left.push_back(r.count[k] - 0.4), right.push_back(r.count[k] + 0.4), top.push_back(e), bottom.push_back(e - o);
    se.push_back(e);
  }
  p.rectangles(left, bottom, right, top, "", RGBA{156, 163, 175, 0.55});
  p.abline_h(0.0, kInk, 1.2);
  p.lines(r.count, se, kRed, 2.0).points(r.count, se, kRed, 5.0);
  p.title(r.model).x_label("Count").y_label("√Frequency");
  if (r.count.size() <= 20) {
    std::vector<std::string> labels;
    for (double c : r.count) labels.push_back(std::format("{:g}", c));
    p.x_ticks(r.count, labels);
  }
  return p;
}

RLayout plot_rootograms(const std::vector<Rootogram>& rs) {
  if (rs.empty()) throw std::invalid_argument("plot_rootograms: no rootograms");
  double lo = 0, hi = 0;
  for (const auto& r : rs)
    for (std::size_t k = 0; k < r.count.size(); ++k) {
      const double e = std::sqrt(r.expected[k]);
      lo = std::min(lo, e - std::sqrt(r.observed[k])), hi = std::max(hi, e);
    }
  const double pad = 0.05 * (hi - lo);
  const std::size_t cols = grid_cols(rs.size());
  auto layout = RLayout::create((rs.size() + cols - 1) / cols, cols);
  for (const auto& r : rs) {
    auto p = plot_rootogram(r);
    p.y_limits(lo - pad, hi + pad);
    layout.add(p);
  }
  layout.title("Hanging rootograms: bars hang from the expected frequencies")
      .size(380 * cols + 40, 420 * ((rs.size() + cols - 1) / cols) + 40)
      .fit_panels();
  return layout;
}

MeanVariance mean_variance(const std::vector<double>& observed, const std::vector<double>& fitted, std::size_t groups) {
  if (observed.size() != fitted.size()) throw std::invalid_argument("mean_variance: sizes differ");
  if (groups == 0 || fitted.size() < groups) throw std::invalid_argument("mean_variance: fewer observations than groups");
  const auto idx = order_of(fitted);
  MeanVariance m;
  for (auto [a, b] : equal_groups(fitted.size(), groups)) {
    double sm = 0, sv = 0;
    for (std::size_t k = a; k < b; ++k) {
      const double d = observed[idx[k]] - fitted[idx[k]];
      sm += fitted[idx[k]], sv += d * d;
    }
    const double c = static_cast<double>(b - a);
    m.mean.push_back(sm / c), m.variance.push_back(sv / c), m.size.push_back(b - a);
  }
  return m;
}

RPlot plot_mean_variance(const MeanVariance& m, const std::vector<VarianceFunction>& curves) {
  std::vector<double> lx, ly;
  for (std::size_t g = 0; g < m.mean.size(); ++g)
    if (m.mean[g] > 0 && m.variance[g] > 0) lx.push_back(std::log10(m.mean[g])), ly.push_back(std::log10(m.variance[g]));
  if (lx.empty()) throw std::invalid_argument("plot_mean_variance: no group has a positive mean and variance");
  auto [x0, x1] = std::ranges::minmax(lx);
  if (x1 - x0 < 0.2) x0 -= 0.1, x1 += 0.1;
  const auto grid = linspace(x0, x1, 80);
  double y0 = std::ranges::min(ly), y1 = std::ranges::max(ly);
  auto p = RPlot::create();
  std::vector<std::string> labels;
  std::vector<RGBA> colors;
  for (std::size_t c = 0; c < curves.size(); ++c) {
    std::vector<double> cx, cy;
    for (double l : grid) {
      const double v = curves[c].variance(std::pow(10.0, l));
      if (v > 0 && std::isfinite(v)) cx.push_back(l), cy.push_back(std::log10(v));
    }
    if (cx.empty()) continue;
    y0 = std::min(y0, std::ranges::min(cy)), y1 = std::max(y1, std::ranges::max(cy));
    p.lines(cx, cy, graphics::class_color(c + 1), 2.2);
    labels.push_back(curves[c].label), colors.push_back(graphics::class_color(c + 1));
  }
  p.points(lx, ly, kInk, 6.0);
  labels.push_back("grouped data"), colors.push_back(kInk);
  p.legend(labels, colors);
  const double pad = 0.05 * std::max(y1 - y0, 0.2);
  auto [xt, xl] = log_ticks(x0, x1);
  auto [yt, yl] = log_ticks(y0 - pad, y1 + pad);
  p.x_ticks(xt, xl).y_ticks(yt, yl).y_limits(y0 - pad, y1 + pad);
  p.title("Mean–variance relationship")
      .subtitle(std::format("{} groups of similar fitted mean", m.mean.size()))
      .x_label("Mean (log scale)")
      .y_label("Variance (log scale)");
  return p;
}

// ---------------------------------------------------------------- separation

RPlot plot_coefficient_iterations(const GLM& fit, const std::vector<double>& reference,
                                  const std::string& reference_label) {
  const auto& names = fit.coefficient_names();
  if (!reference.empty() && reference.size() != names.size())
    throw std::invalid_argument("plot_coefficient_iterations: one reference value per coefficient");
  const auto h = fit.iteration_history();
  const auto it = h.get_column("iteration").values();
  auto p = RPlot::create();
  std::vector<RGBA> colors;
  std::vector<std::string> labels;
  double lo = 0, hi = 0;
  for (double r : reference) lo = std::min(lo, r), hi = std::max(hi, r);
  for (std::size_t j = 0; j < names.size(); ++j) {
    const auto col = graphics::class_color(j);
    const auto beta = h.get_column("beta:" + names[j]).values();
    for (double b : beta) lo = std::min(lo, b), hi = std::max(hi, b);
    p.lines(it, beta, col, 2.2).points(it, beta, col, 4.5);
    if (!reference.empty()) p.abline_h(reference[j], RGBA{col.r, col.g, col.b, 0.55}, 1.2);
    labels.push_back(names[j]), colors.push_back(col);
  }
  if (!reference.empty()) labels.push_back(reference_label + " (thin lines)"), colors.push_back(kLight);
  p.legend(labels, colors);
  const double span = std::max(hi - lo, 1e-9);
  p.y_limits(lo - 0.05 * span, hi + (0.12 + 0.08 * static_cast<double>(labels.size())) * span);  // room for the legend
  const std::string sub = std::format("{} iterations; converged: {}; boundary: {}", fit.iterations(),
                                      fit.converged() ? "yes" : "no", fit.boundary() ? "yes" : "no");
  p.title("Coefficients by iteration").subtitle(sub).x_label("IRLS iteration").y_label("Coefficient");
  return p;
}

// ---------------------------------------------------------------- multinomial and ordinal

DesignSweep sweep_design(const DenseMatrix<double>& design, std::size_t column, std::size_t points) {
  if (design.rows() == 0 || column >= design.cols() || points < 2)
    throw std::invalid_argument("sweep_design: empty design, column out of range or fewer than two points");
  double lo = design(0, column), hi = lo;
  for (std::size_t i = 0; i < design.rows(); ++i) lo = std::min(lo, design(i, column)), hi = std::max(hi, design(i, column));
  const auto means = column_means(design);
  DesignSweep s{linspace(lo, hi, points), DenseMatrix<double>(points, design.cols())};
  for (std::size_t r = 0; r < points; ++r)
    for (std::size_t j = 0; j < design.cols(); ++j) s.design(r, j) = j == column ? s.values[r] : means[j];
  return s;
}

RPlot plot_class_probabilities(const std::vector<double>& x, const DenseMatrix<double>& probabilities,
                               const std::vector<std::string>& classes, bool stacked, const std::string& x_label) {
  if (probabilities.rows() != x.size() || probabilities.cols() != classes.size() || x.empty())
    throw std::invalid_argument("plot_class_probabilities: shapes do not match");
  auto p = RPlot::create();
  std::vector<RGBA> colors;
  std::vector<double> below(x.size(), 0.0);
  for (std::size_t c = 0; c < classes.size(); ++c) {
    const auto col = graphics::class_color(c);
    std::vector<double> v(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) v[i] = probabilities(i, c);
    if (stacked) {
      std::vector<double> top(x.size());
      for (std::size_t i = 0; i < x.size(); ++i) top[i] = below[i] + v[i];
      p.ribbon(x, below, top, RGBA{col.r, col.g, col.b, 0.75});
      below = top;
    } else {
      p.lines(x, v, col, 2.5);
    }
    colors.push_back(col);
  }
  p.legend(classes, colors).y_limits(0, 1);
  p.title(stacked ? "Class probabilities (stacked)" : "Class probabilities").x_label(x_label).y_label("Probability");
  return p;
}

RPlot plot_multinomial_regions(const MultinomialLogisticResult& fit, const DenseMatrix<double>& design,
                               const std::vector<std::size_t>& labels, std::size_t x_column, std::size_t y_column,
                               const std::vector<std::string>& classes, const std::array<std::string, 2>& axis_names,
                               std::size_t resolution) {
  if (x_column >= design.cols() || y_column >= design.cols() || x_column == y_column)
    throw std::invalid_argument("plot_multinomial_regions: columns must be distinct and in range");
  if (labels.size() != design.rows()) throw std::invalid_argument("plot_multinomial_regions: one label per row");
  auto row = DenseMatrix<double>(1, design.cols());
  const auto means = column_means(design);
  for (std::size_t j = 0; j < design.cols(); ++j) row(0, j) = means[j];
  const auto classify = [&](double a, double b) {
    row(0, x_column) = a, row(0, y_column) = b;
    const auto pr = fit.predict(row);
    std::size_t best = 0;
    for (std::size_t c = 1; c < pr.cols(); ++c)
      if (pr(0, c) > pr(0, best)) best = c;
    return best;
  };
  auto p = RPlot::create();
  graphics::add_class_regions(p, classify, padded_box(design, x_column, y_column), resolution, region_fills(classes.size()));
  std::vector<double> px, py;
  for (std::size_t i = 0; i < design.rows(); ++i) px.push_back(design(i, x_column)), py.push_back(design(i, y_column));
  class_points(p, px, py, labels, classes);
  p.title("Decision regions").subtitle("other columns at their means").x_label(axis_names[0]).y_label(axis_names[1]);
  return p;
}

RPlot plot_discriminant_regions(const RegularizedDiscriminantFit& fit, const DenseMatrix<double>& predictors,
                                const std::vector<std::string>& labels, std::size_t x_column, std::size_t y_column,
                                const std::array<std::string, 2>& axis_names, std::size_t resolution) {
  if (x_column >= predictors.cols() || y_column >= predictors.cols() || x_column == y_column)
    throw std::invalid_argument("plot_discriminant_regions: columns must be distinct and in range");
  if (labels.size() != predictors.rows()) throw std::invalid_argument("plot_discriminant_regions: one label per row");
  const auto& classes = fit.classes();
  std::vector<std::size_t> idx;
  for (const auto& l : labels) {
    const auto it = std::ranges::find(classes, l);
    if (it == classes.end()) throw std::invalid_argument("plot_discriminant_regions: unknown label " + l);
    idx.push_back(static_cast<std::size_t>(it - classes.begin()));
  }
  auto row = DenseMatrix<double>(1, predictors.cols());
  const auto means = column_means(predictors);
  for (std::size_t j = 0; j < predictors.cols(); ++j) row(0, j) = means[j];
  const auto classify = [&](double a, double b) {
    row(0, x_column) = a, row(0, y_column) = b;
    const auto pr = fit.predict(row);
    return static_cast<std::size_t>(std::ranges::find(classes, pr.class_label[0]) - classes.begin());
  };
  auto p = RPlot::create();
  graphics::add_class_regions(p, classify, padded_box(predictors, x_column, y_column), resolution,
                              region_fills(classes.size()));
  std::vector<double> px, py;
  for (std::size_t i = 0; i < predictors.rows(); ++i) px.push_back(predictors(i, x_column)), py.push_back(predictors(i, y_column));
  class_points(p, px, py, idx, classes);
  const auto& cm = fit.class_means();
  const double r95 = std::sqrt(random::chi_squared_quantile(0.95, 2));
  const auto box = padded_box(predictors, x_column, y_column);
  for (std::size_t c = 0; c < classes.size(); ++c) {
    const auto& s = fit.class_covariances()[c];
    const auto [ex, ey] = ellipse_points(cm(c, x_column), cm(c, y_column), s(x_column, x_column), s(x_column, y_column),
                                         s(y_column, y_column), r95);
    // Draw only the runs of the ellipse inside the plotted box.
    std::vector<double> rx, ry;
    const auto flush = [&] {
      if (rx.size() >= 2) p.lines(rx, ry, graphics::class_color(c), 1.6);
      rx.clear(), ry.clear();
    };
    for (std::size_t k = 0; k < ex.size(); ++k) {
      if (ex[k] >= box[0] && ex[k] <= box[1] && ey[k] >= box[2] && ey[k] <= box[3]) rx.push_back(ex[k]), ry.push_back(ey[k]);
      else flush();
    }
    flush();
    p.points({cm(c, x_column)}, {cm(c, y_column)}, kInk, 13.0);
    p.points({cm(c, x_column)}, {cm(c, y_column)}, graphics::class_color(c), 9.0);
  }
  p.x_limits(box[0], box[1]).y_limits(box[2], box[3]);
  p.title("Discriminant regions")
      .subtitle(predictors.cols() > 2 ? "large markers: class means; ellipses: 95% fitted covariance; others at their means"
                                      : "large markers: class means; ellipses: 95% of each fitted covariance")
      .x_label(axis_names[0]).y_label(axis_names[1]);
  return p;
}

RLayout plot_ordinal_probabilities(const OrdinalRegressionResult& fit, const DenseMatrix<double>& design,
                                   std::size_t column, const std::vector<std::string>& levels,
                                   const std::string& x_label) {
  if (levels.size() != fit.cutpoints.size() + 1)
    throw std::invalid_argument("plot_ordinal_probabilities: one level name per category");
  if (column >= design.cols() || fit.coefficients.size() != design.cols())
    throw std::invalid_argument("plot_ordinal_probabilities: column out of range or design does not match the fit");
  const auto s = sweep_design(design, column, 121);
  const auto prob = fit.predict(s.design);
  auto cum = RPlot::create();
  std::vector<std::string> labels;
  std::vector<RGBA> colors;
  const auto means = column_means(design);
  double other = 0;
  for (std::size_t j = 0; j < design.cols(); ++j)
    if (j != column) other += means[j] * fit.coefficients[j];
  const double beta = fit.coefficients[column];
  for (std::size_t k = 0; k < fit.cutpoints.size(); ++k) {
    std::vector<double> v(s.values.size());
    for (std::size_t i = 0; i < v.size(); ++i) {
      double c = 0;
      for (std::size_t m = 0; m <= k; ++m) c += prob(i, m);
      v[i] = c;
    }
    const auto col = graphics::class_color(k);
    cum.lines(s.values, v, col, 2.5);
    if (beta != 0) {
      const double at = (fit.cutpoints[k] - other) / beta;
      if (at >= s.values.front() && at <= s.values.back()) cum.abline_v(at, RGBA{col.r, col.g, col.b, 0.6}, 1.2);
    }
    labels.push_back("P(Y ≤ " + levels[k] + ")"), colors.push_back(col);
  }
  cum.abline_h(0.5, kLight, 1.0).legend(labels, colors).y_limits(0, 1);
  cum.title("Cumulative probabilities").subtitle("vertical lines: cut-points").x_label(x_label).y_label("Probability");
  auto cat = plot_class_probabilities(s.values, prob, levels, false, x_label);
  cat.title("Category probabilities");
  auto layout = RLayout::create(1, 2);
  layout.add(cum).add(cat).size(1100, 460).fit_panels();
  return layout;
}

ThresholdSlopes threshold_slopes(const DenseMatrix<double>& design, const std::vector<std::int64_t>& labels,
                                 const OrdinalRegressionResult& pooled, const std::vector<std::string>& names,
                                 const std::vector<std::string>& levels, double level,
                                 const std::vector<double>& weights) {
  const std::size_t n = design.rows(), p = design.cols();
  if (!weights.empty() && weights.size() != n) throw std::invalid_argument("threshold_slopes: one weight per row");
  for (double w : weights)
    if (!(w > 0) || !std::isfinite(w)) throw std::invalid_argument("threshold_slopes: weights must be positive");
  if (labels.size() != n || names.size() != p || pooled.coefficients.size() != p)
    throw std::invalid_argument("threshold_slopes: sizes do not match");
  if (levels.size() != pooled.cutpoints.size() + 1) throw std::invalid_argument("threshold_slopes: one level name per category");
  const std::size_t q = pooled.cutpoints.size();
  if (pooled.covariance.rows() != q + p) throw std::invalid_argument("threshold_slopes: the pooled fit has no covariance");
  if (!(level > 0 && level < 1)) throw std::invalid_argument("threshold_slopes: level must be in (0, 1)");
  std::vector<std::int64_t> classes(labels.begin(), labels.end());
  std::ranges::sort(classes);
  classes.erase(std::unique(classes.begin(), classes.end()), classes.end());
  if (classes.size() != q + 1) throw std::invalid_argument("threshold_slopes: labels do not match the pooled fit");
  const double z = random::normal_quantile(0.5 + level / 2);
  ThresholdSlopes t;
  t.names = names, t.level = level;
  Rows x(n, std::vector<double>(p + 1, 1.0));
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < p; ++j) x[i][j + 1] = design(i, j);
  for (std::size_t k = 0; k < q; ++k) {
    std::vector<double> y(n);
    for (std::size_t i = 0; i < n; ++i) y[i] = labels[i] > classes[k] ? 1.0 : 0.0;
    const auto [b, cov] = logistic_fit(x, y, weights, "threshold_slopes");
    std::vector<double> e, lo, hi;
    for (std::size_t j = 0; j < p; ++j) {
      const double se = std::sqrt(cov[j + 1][j + 1]);
      e.push_back(b[j + 1]), lo.push_back(b[j + 1] - z * se), hi.push_back(b[j + 1] + z * se);
    }
    t.splits.push_back("> " + levels[k]);
    t.estimate.push_back(e), t.lower.push_back(lo), t.upper.push_back(hi);
  }
  for (std::size_t j = 0; j < p; ++j) {
    const double se = std::sqrt(pooled.covariance(q + j, q + j)), b = pooled.coefficients[j];
    t.pooled.push_back(b), t.pooled_lower.push_back(b - z * se), t.pooled_upper.push_back(b + z * se);
  }
  return t;
}

RLayout plot_threshold_slopes(const ThresholdSlopes& t) {
  if (t.names.empty() || t.splits.empty()) throw std::invalid_argument("plot_threshold_slopes: nothing to draw");
  const std::size_t cols = grid_cols(t.names.size()), rows = (t.names.size() + cols - 1) / cols;
  auto layout = RLayout::create(rows, cols);
  const double k = static_cast<double>(t.splits.size());
  std::vector<double> at(t.splits.size());
  std::iota(at.begin(), at.end(), 0.0);
  for (std::size_t j = 0; j < t.names.size(); ++j) {
    auto p = RPlot::create();
    p.ribbon({-0.5, k - 0.5}, {t.pooled_lower[j], t.pooled_lower[j]}, {t.pooled_upper[j], t.pooled_upper[j]},
             RGBA{220, 38, 38, 0.15});
    p.abline_h(t.pooled[j], kRed, 1.8);
    std::vector<double> e, lo, hi;
    for (std::size_t s = 0; s < t.splits.size(); ++s)
      e.push_back(t.estimate[s][j]), lo.push_back(t.lower[s][j]), hi.push_back(t.upper[s][j]);
    p.error_bars(at, lo, hi, 0.12, kBlue, 2.0).points(at, e, kBlue, 7.0);
    p.x_ticks(at, t.splits).x_limits(-0.5, k - 0.5);
    p.title(t.names[j]).x_label("Binary split").y_label("Slope (log odds)");
    layout.add(p);
  }
  layout.title(std::format("Slopes by split ({:.0f}% intervals); red band: proportional-odds slope", 100 * t.level))
      .size(std::max<std::size_t>(520, 420 * cols), 420 * rows + 40)
      .fit_panels();
  return layout;
}

// ---------------------------------------------------------------- beta, Dirichlet, Tweedie

std::vector<double> beta_weighted_residuals(const BetaRegressionResult& fit, const std::vector<double>& response) {
  const auto& mu = fit.fitted.mean;
  const auto& phi = fit.fitted.precision;
  if (mu.size() != response.size() || phi.size() != response.size())
    throw std::invalid_argument("beta_weighted_residuals: sizes differ");
  std::vector<double> r(response.size());
  for (std::size_t i = 0; i < r.size(); ++i) {
    const double y = response[i];
    if (!(y > 0 && y < 1)) throw std::invalid_argument("beta_weighted_residuals: responses must be in (0, 1)");
    const double a = mu[i] * phi[i], b = (1 - mu[i]) * phi[i];
    const double ystar = std::log(y / (1 - y)), mstar = random::digamma(a) - random::digamma(b);
    r[i] = (ystar - mstar) / std::sqrt(random::trigamma(a) + random::trigamma(b));
  }
  return r;
}

RLayout plot_beta_regression(const BetaRegressionResult& fit, const DenseMatrix<double>& mean_design,
                             const DenseMatrix<double>& precision_design, const std::vector<double>& response,
                             std::size_t column, const std::string& x_label,
                             const std::vector<double>& precision_row) {
  if (mean_design.rows() != response.size() || precision_design.rows() != response.size())
    throw std::invalid_argument("plot_beta_regression: sizes differ");
  if (!precision_row.empty() && precision_row.size() != precision_design.cols())
    throw std::invalid_argument("plot_beta_regression: one precision value per precision-design column");
  const auto s = sweep_design(mean_design, column, 101);
  DenseMatrix<double> z(s.values.size(), precision_design.cols());
  const auto m = precision_row.empty() ? column_means(precision_design) : precision_row;
  for (std::size_t i = 0; i < z.rows(); ++i)
    for (std::size_t j = 0; j < z.cols(); ++j) z(i, j) = m[j];
  const auto pr = fit.predict(s.design, z);
  std::vector<double> q05, q25, q75, q95;
  for (std::size_t i = 0; i < s.values.size(); ++i) {
    const double a = pr.mean[i] * pr.precision[i], b = (1 - pr.mean[i]) * pr.precision[i];
    q05.push_back(random::beta_quantile(.05, a, b)), q25.push_back(random::beta_quantile(.25, a, b));
    q75.push_back(random::beta_quantile(.75, a, b)), q95.push_back(random::beta_quantile(.95, a, b));
  }
  std::vector<double> xs(response.size());
  for (std::size_t i = 0; i < xs.size(); ++i) xs[i] = mean_design(i, column);
  auto a = RPlot::create();
  a.ribbon(s.values, q05, q95, RGBA{37, 99, 235, 0.14}).ribbon(s.values, q25, q75, RGBA{37, 99, 235, 0.22});
  a.points(xs, response, RGBA{17, 24, 39, 0.55}, 4.5).lines(s.values, pr.mean, kBlue, 2.5);
  a.title("Fitted mean").subtitle("bands: 50% and 90% of the fitted beta distribution").x_label(x_label).y_label("Response");
  const auto r = beta_weighted_residuals(fit, response);
  std::vector<double> eta;
  for (double m : fit.fitted.mean) eta.push_back(std::log(m / (1 - m)));
  auto b = RPlot::create();
  b.points(eta, r, kPoint, 4.5).abline_h(0, kGrey, 1.0).abline_h(2, kLight, 1.0).abline_h(-2, kLight, 1.0);
  b.title("Weighted residuals").x_label("Linear predictor (logit mean)").y_label("Standardized weighted residual");
  auto c = normal_qq(r, "Normal QQ of weighted residuals");
  auto layout = RLayout::create(1, 3);
  layout.add(a).add(b).add(c).size(1380, 460).fit_panels();
  return layout;
}

std::array<double, 2> ternary_xy(double a, double b, double c) {
  if (a < 0 || b < 0 || c < 0 || a + b + c <= 0) throw std::invalid_argument("ternary_xy: parts must be nonnegative and not all zero");
  const double s = a + b + c;
  return {(b + 0.5 * c) / s, std::numbers::sqrt3 / 2 * c / s};
}

RPlot ternary_frame(const std::array<std::string, 3>& parts) {
  auto p = RPlot::create();
  const double h = std::numbers::sqrt3 / 2;
  for (int k = 1; k < 5; ++k) {
    const double t = 0.2 * k;
    const auto seg = [&](std::array<double, 3> u, std::array<double, 3> v) {
      const auto a = ternary_xy(u[0], u[1], u[2]), b = ternary_xy(v[0], v[1], v[2]);
      p.segments({a[0]}, {a[1]}, {b[0]}, {b[1]}, RGBA{209, 213, 219}, 1.0);
    };
    seg({t, 1 - t, 0}, {t, 0, 1 - t});
    seg({1 - t, t, 0}, {0, t, 1 - t});
    seg({1 - t, 0, t}, {0, 1 - t, t});
  }
  p.polygon({0, 1, 0.5}, {0, 0, h}, kInk, false);
  p.text(-0.02, -0.06, parts[0], kInk, 14).text(1.02, -0.06, parts[1], kInk, 14).text(0.5, h + 0.05, parts[2], kInk, 14);
  p.hide_axes(true).show_grid(false).x_limits(-0.12, 1.12).y_limits(-0.12, h + 0.1).size(640, 600);
  return p;
}

RPlot plot_dirichlet_path(const DirichletRegression& fit, const DenseMatrix<double>& response,
                          const DenseMatrix<double>& path_mean_design, const DenseMatrix<double>& path_precision_design,
                          const std::vector<double>& values, const std::array<std::string, 3>& parts,
                          const std::string& x_label) {
  if (response.cols() != 3) throw std::invalid_argument("plot_dirichlet_path: the response must have three parts");
  if (values.size() < 2 || path_mean_design.rows() != values.size() || path_precision_design.rows() != values.size())
    throw std::invalid_argument("plot_dirichlet_path: need at least two path rows of matching sizes");
  const auto pr = fit.predict(path_mean_design, path_precision_design);
  auto p = ternary_frame(parts);
  std::vector<double> ox, oy;
  for (std::size_t i = 0; i < response.rows(); ++i) {
    const auto xy = ternary_xy(response(i, 0), response(i, 1), response(i, 2));
    ox.push_back(xy[0]), oy.push_back(xy[1]);
  }
  some_points(p, ox, oy, RGBA{107, 114, 128, 0.55}, 4.5);
  std::vector<double> px, py;
  for (std::size_t i = 0; i < values.size(); ++i) {
    const auto xy = ternary_xy(pr.mean(i, 0), pr.mean(i, 1), pr.mean(i, 2));
    px.push_back(xy[0]), py.push_back(xy[1]);
  }
  p.lines(px, py, kBlue, 3.0);
  const std::size_t last = values.size() - 1;
  for (std::size_t k : {last / 4, last / 2, 3 * last / 4}) {
    p.points({px[k]}, {py[k]}, kRed, 7.0);
    const auto label = std::format("{} = {}", x_label, graphics::format_value(values[k], 1));
    p.text(px[k] + 0.04 + 0.0085 * static_cast<double>(label.size()), py[k], label, kInk, 11);
  }
  p.title("Fitted compositions")
      .subtitle(std::format("blue path: fitted mean as {} rises from {} to {}", x_label,
                            graphics::format_value(values.front(), 2), graphics::format_value(values.back(), 2)));
  p.margins(40, 40, 96, 30);
  return p;
}

RPlot plot_dirichlet_paths(const DirichletRegression& fit, const DenseMatrix<double>& mean_design,
                           const DenseMatrix<double>& precision_design, const DenseMatrix<double>& response,
                           std::size_t column, const std::array<std::string, 3>& parts, const std::string& x_label) {
  if (response.rows() != mean_design.rows() || precision_design.rows() != mean_design.rows())
    throw std::invalid_argument("plot_dirichlet_paths: sizes differ");
  const auto s = sweep_design(mean_design, column, 101);
  const auto zm = column_means(precision_design);
  DenseMatrix<double> z(s.values.size(), precision_design.cols());
  for (std::size_t i = 0; i < z.rows(); ++i)
    for (std::size_t j = 0; j < z.cols(); ++j) z(i, j) = zm[j];
  return plot_dirichlet_path(fit, response, s.design, z, s.values, parts, x_label);
}

RPlot plot_tweedie_profile(const TweedieRegressionResult& fit, double level) {
  if (fit.profile.size() < 3) throw std::invalid_argument("plot_tweedie_profile: need at least three profile points");
  auto pts = fit.profile;
  std::ranges::sort(pts, {}, &TweedieProfilePoint::power);
  std::vector<double> x, y;
  for (const auto& q : pts)
    if (std::isfinite(q.log_likelihood)) x.push_back(q.power), y.push_back(q.log_likelihood);
  if (x.size() < 3) throw std::invalid_argument("plot_tweedie_profile: need at least three finite profile points");
  const auto best = static_cast<std::size_t>(std::ranges::max_element(y) - y.begin());
  const double cut = y[best] - random::chi_squared_quantile(level, 1) / 2;
  const auto cross = [&](std::size_t a, std::size_t b) {
    return x[a] + (cut - y[a]) * (x[b] - x[a]) / (y[b] - y[a]);
  };
  double lo = kNaN, hi = kNaN;
  for (std::size_t i = best; i-- > 0;)
    if (y[i] < cut) { lo = cross(i, i + 1); break; }
  for (std::size_t i = best + 1; i < x.size(); ++i)
    if (y[i] < cut) { hi = cross(i - 1, i); break; }
  auto p = RPlot::create();
  p.lines(x, y, kBlue, 2.2).points(x, y, kBlue, 4.5);
  p.abline_h(cut, kRed, 1.2).abline_v(fit.power, kGrey, 1.2);
  const auto show = [](double v) { return std::isfinite(v) ? std::format("{:.3f}", v) : std::string("search bound"); };
  if (std::isfinite(lo)) p.abline_v(lo, kLight, 1.0);
  if (std::isfinite(hi)) p.abline_v(hi, kLight, 1.0);
  p.title("Profile likelihood of the variance power")
      .subtitle(std::format("estimated power {:.3f}; {:.0f}% interval [{}, {}]", fit.power, 100 * level, show(lo), show(hi)))
      .x_label("Variance power p")
      .y_label("Profile log likelihood");
  return p;
}

// ---------------------------------------------------------------- profile likelihood

LikelihoodProfile likelihood_profile(std::string parameter, double estimate, double standard_error,
                                     const std::function<double(double)>& profile, double level, std::size_t points,
                                     double width, double lower_bound, double upper_bound) {
  if (!(lower_bound <= estimate && estimate <= upper_bound))
    throw std::invalid_argument("likelihood_profile: the bounds must contain the estimate");
  if (!(standard_error > 0) || !std::isfinite(standard_error))
    throw std::invalid_argument("likelihood_profile: standard error must be positive");
  if (points < 5 || !(width > 0) || !(level > 0 && level < 1))
    throw std::invalid_argument("likelihood_profile: need at least five points, positive width and level in (0, 1)");
  LikelihoodProfile p;
  p.parameter = std::move(parameter), p.estimate = estimate, p.standard_error = standard_error, p.level = level;
  p.max_log_likelihood = profile(estimate);
  const auto ci = profile_likelihood_interval(estimate, profile,
                                              {.confidence_level = level, .lower_bound = lower_bound,
                                               .upper_bound = upper_bound, .initial_step = standard_error});
  p.lower = ci.lower.value, p.upper = ci.upper.value;
  const double z = random::normal_quantile(0.5 + level / 2);
  p.wald_lower = estimate - z * standard_error, p.wald_upper = estimate + z * standard_error;
  double half = width * standard_error;
  if (std::isfinite(p.lower)) half = std::max(half, 1.15 * (estimate - p.lower));
  if (std::isfinite(p.upper)) half = std::max(half, 1.15 * (p.upper - estimate));
  p.value = linspace(std::max(estimate - half, lower_bound), std::min(estimate + half, upper_bound), points);
  for (double v : p.value) p.log_likelihood.push_back(profile(v));
  return p;
}

RPlot plot_likelihood_profile(const LikelihoodProfile& p) {
  if (p.value.empty()) throw std::invalid_argument("plot_likelihood_profile: empty profile");
  const double cut = random::chi_squared_quantile(p.level, 1);
  const double top = 3.0 * cut;
  std::vector<double> x, d, wx, w;
  for (std::size_t i = 0; i < p.value.size(); ++i) {
    const double v = 2 * (p.max_log_likelihood - p.log_likelihood[i]);
    if (std::isfinite(v) && v <= top) x.push_back(p.value[i]), d.push_back(v);
    const double q = std::pow((p.value[i] - p.estimate) / p.standard_error, 2);
    if (q <= top) wx.push_back(p.value[i]), w.push_back(q);
  }
  auto plot = RPlot::create();
  plot.lines(wx, w, kGrey, 2.0).lines(x, d, kBlue, 2.5);
  plot.abline_h(cut, kRed, 1.2);
  plot.abline_v(p.lower, kBlue, 1.0).abline_v(p.upper, kBlue, 1.0);
  plot.abline_v(p.wald_lower, kLight, 1.0).abline_v(p.wald_upper, kLight, 1.0);
  plot.legend({"profile likelihood ratio", "Wald (quadratic)"}, {kBlue, kGrey});
  plot.y_limits(0, top);
  plot.title("Profile likelihood")
      .subtitle(std::format("{:.0f}% intervals: likelihood ratio [{}, {}], Wald [{}, {}]", 100 * p.level,
                            graphics::format_value(p.lower, 3), graphics::format_value(p.upper, 3),
                            graphics::format_value(p.wald_lower, 3), graphics::format_value(p.wald_upper, 3)))
      .x_label(p.parameter)
      .y_label("2 × drop in log likelihood");
  return plot;
}

// ---------------------------------------------------------------- GEE

RLayout plot_gee_correlation(const GEEFit& fit, GEECorrelation correlation, std::size_t cluster_size,
                             const std::vector<std::string>& names) {
  if (cluster_size == 0) throw std::invalid_argument("plot_gee_correlation: cluster size must be positive");
  if (names.size() != fit.coefficients.size() || fit.model_covariance.rows() != names.size() ||
      fit.sandwich_covariance.rows() != names.size())
    throw std::invalid_argument("plot_gee_correlation: one name per coefficient, with both covariances");
  std::vector<std::vector<double>> r(cluster_size, std::vector<double>(cluster_size, 0.0));
  for (std::size_t i = 0; i < cluster_size; ++i)
    for (std::size_t j = 0; j < cluster_size; ++j) {
      const double gap = std::abs(static_cast<double>(i) - static_cast<double>(j));
      r[i][j] = i == j ? 1.0
                : correlation == GEECorrelation::Exchangeable ? fit.correlation_parameter
                : correlation == GEECorrelation::AR1          ? std::pow(fit.correlation_parameter, gap)
                                                              : 0.0;
    }
  std::vector<std::string> visits;
  for (std::size_t i = 0; i < cluster_size; ++i) visits.push_back(std::to_string(i + 1));
  auto a = RPlot::create();
  graphics::add_heatmap(a, r, {.row_labels = visits, .col_labels = visits,
                               .scale = graphics::ColorScale::diverging(-1, 1, 0),
                               .show_values = cluster_size <= 8, .color_bar_label = "correlation"});
  const char* kind = correlation == GEECorrelation::Exchangeable ? "exchangeable"
                     : correlation == GEECorrelation::AR1        ? "AR(1)"
                                                                 : "independence";
  a.title("Working correlation").subtitle(std::format("{}, parameter {:.3f}", kind, fit.correlation_parameter))
      .x_label("Visit").y_label("Visit");
  std::vector<double> m, s;
  for (std::size_t j = 0; j < names.size(); ++j)
    m.push_back(std::sqrt(fit.model_covariance(j, j))), s.push_back(std::sqrt(fit.sandwich_covariance(j, j)));
  const double hi = 1.15 * std::max(std::ranges::max(m), std::ranges::max(s));
  auto b = RPlot::create();
  b.abline(0.0, 1.0, kGrey, 1.2).points(m, s, kBlue, 7.0);
  for (std::size_t j = 0; j < names.size(); ++j) b.text(m[j], s[j] + 0.05 * hi, names[j], kInk, 10);
  b.x_limits(0, hi).y_limits(0, hi);
  b.title("Standard errors").subtitle("off the line: the working correlation is wrong")
      .x_label("Model-based SE").y_label("Sandwich SE");
  auto layout = RLayout::create(1, 2);
  layout.add(a).add(b).size(1100, 480).fit_panels();
  return layout;
}

} // namespace datamunge::stats
