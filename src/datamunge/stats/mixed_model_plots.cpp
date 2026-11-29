/// @file mixed_model_plots.cpp
/// @brief Figures for mixed, longitudinal and panel models.

#include <datamunge/stats/mixed_model_plots.hpp>

#include "model_plot_helpers.hpp"

#include <datamunge/plot/heatmap.hpp>
#include <datamunge/plot/palette.hpp>
#include <datamunge/random/distributions.hpp>
#include <datamunge/stats/repeated_measures_anova.hpp>

#include <algorithm>
#include <cmath>
#include <format>
#include <limits>
#include <map>
#include <numeric>
#include <random>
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

double quantile_of(std::vector<double> v, double p) {
  std::ranges::sort(v);
  const double pos = p * static_cast<double>(v.size() - 1);
  const auto lo = static_cast<std::size_t>(std::floor(pos));
  const auto hi = std::min(lo + 1, v.size() - 1);
  return v[lo] + (pos - static_cast<double>(lo)) * (v[hi] - v[lo]);
}

std::string num(double v) { return graphics::format_value(v, std::abs(v) < 1 ? 3 : 2); }

RLayout grid_layout(const std::vector<RPlot>& panels, std::size_t width, std::size_t height) {
  const std::size_t cols = grid_cols(panels.size()), rows = (panels.size() + cols - 1) / cols;
  auto layout = RLayout::create(rows, cols);
  for (const auto& p : panels) layout.add(p);
  layout.size(width * cols, height * rows).fit_panels();
  return layout;
}

} // namespace

// ---------------------------------------------------------------- random effects

std::vector<RandomEffectSet> random_effect_sets(const LMM& fit) {
  std::vector<RandomEffectSet> out;
  const auto& names = fit.random_effect_names();
  for (std::size_t k = 0; k < names.size(); ++k) {
    RandomEffectSet s{names[k], fit.group_labels(), {}, {}};
    for (std::size_t g = 0; g < fit.group_labels().size(); ++g) {
      s.modes.push_back(fit.random_effects()[g][k]);
      s.sds.push_back(std::sqrt(fit.random_effect_conditional_variances()[g][k]));
    }
    out.push_back(std::move(s));
  }
  return out;
}

std::vector<RandomEffectSet> random_effect_sets(const GLMM& fit) {
  std::vector<RandomEffectSet> out;
  const auto& names = fit.random_effect_names();
  for (std::size_t k = 0; k < names.size(); ++k) {
    RandomEffectSet s{names[k], fit.group_labels(), {}, {}};
    for (std::size_t g = 0; g < fit.group_labels().size(); ++g) s.modes.push_back(fit.random_effects()[g][k]);
    out.push_back(std::move(s));
  }
  return out;
}

RLayout plot_caterpillar(const std::vector<RandomEffectSet>& sets, double level) {
  check_level(level, "plot_caterpillar");
  if (sets.empty()) throw std::invalid_argument("plot_caterpillar: no random effects");
  const double z = random::normal_quantile((1 + level) / 2);
  std::vector<RPlot> panels;
  std::size_t most = 0;
  for (const auto& s : sets) {
    const std::size_t m = s.modes.size();
    if (s.groups.size() != m || (!s.sds.empty() && s.sds.size() != m) || m == 0)
      throw std::invalid_argument("plot_caterpillar: one label, mode and SD per group");
    most = std::max(most, m);
    std::vector<std::size_t> order(m);
    std::iota(order.begin(), order.end(), 0);
    std::ranges::stable_sort(order, [&](auto a, auto b) { return s.modes[a] < s.modes[b]; });
    auto p = RPlot::create();
    std::vector<double> y, x, lo, hi;
    std::vector<std::string> labels;
    for (std::size_t r = 0; r < m; ++r) {
      const auto g = order[r];
      y.push_back(static_cast<double>(r)), x.push_back(s.modes[g]), labels.push_back(s.groups[g]);
      if (!s.sds.empty()) lo.push_back(s.modes[g] - z * s.sds[g]), hi.push_back(s.modes[g] + z * s.sds[g]);
    }
    if (!lo.empty()) p.segments(lo, y, hi, y, kGrey, 1.6);
    p.points(x, y, kBlue, 5.0);
    double a = std::ranges::min(lo.empty() ? x : lo), b = std::ranges::max(hi.empty() ? x : hi);
    a = std::min(a, 0.0), b = std::max(b, 0.0);
    p.lines({0, 0}, {-0.7, static_cast<double>(m) - 0.3}, kRed, 1.2);
    if (m <= 40) {
      label_rows(p, labels);
      fit_row_labels(p, labels, !s.sds.empty());
    } else {
      p.y_limits(-0.7, static_cast<double>(m) - 0.3).y_label("Group (sorted)");
    }
    const double pad = 0.05 * std::max(b - a, 1e-12);
    p.x_limits(a - pad, b + pad);
    p.title(s.term).x_label("Conditional mode").y_label("");
    if (!s.sds.empty()) p.subtitle(std::format("{:.0f}% conditional intervals", 100 * level));
    panels.push_back(std::move(p));
  }
  const std::size_t height = std::clamp<std::size_t>(120 + 16 * most, 360, 1400);
  auto layout = RLayout::create(1, panels.size());
  for (const auto& p : panels) layout.add(p);
  layout.size(460 * panels.size(), height).fit_panels();
  return layout;
}

RLayout plot_random_effects_qq(const std::vector<RandomEffectSet>& sets) {
  if (sets.empty()) throw std::invalid_argument("plot_random_effects_qq: no random effects");
  std::vector<RPlot> panels;
  for (const auto& s : sets) {
    if (s.modes.size() < 3) throw std::invalid_argument("plot_random_effects_qq: need at least three groups");
    auto sorted = s.modes;
    std::ranges::sort(sorted);
    const double n = static_cast<double>(sorted.size());
    std::vector<double> q(sorted.size());
    for (std::size_t i = 0; i < q.size(); ++i) q[i] = random::normal_quantile((static_cast<double>(i) + 0.5) / n);
    const double z1 = random::normal_quantile(0.25), z3 = random::normal_quantile(0.75);
    const double r1 = quantile_of(sorted, 0.25), r3 = quantile_of(sorted, 0.75);
    const double slope = (r3 - r1) / (z3 - z1);
    auto p = RPlot::create();
    p.points(q, sorted, kPoint, 5.0).abline(r1 - slope * z1, slope, kRed, 1.5);
    p.title(s.term).subtitle("line through the quartiles").x_label("Normal quantile").y_label("Conditional mode");
    panels.push_back(std::move(p));
  }
  return grid_layout(panels, 440, 400);
}

RLayout plot_spaghetti(const LMM& fit, const std::vector<double>& time, const std::string& time_name,
                       std::size_t max_groups) {
  const std::size_t n = fit.response().size();
  if (time.size() != n) throw std::invalid_argument("plot_spaghetti: one time per row used in the fit");
  if (max_groups == 0) throw std::invalid_argument("plot_spaghetti: max_groups must be positive");
  const auto marginal = fit.marginal_fitted_values();
  const std::size_t groups = fit.group_labels().size();
  std::vector<std::size_t> order(groups);
  std::iota(order.begin(), order.end(), 0);
  std::ranges::stable_sort(order, [&](auto a, auto b) { return fit.random_effects()[a][0] < fit.random_effects()[b][0]; });
  std::vector<std::size_t> chosen;
  const std::size_t shown = std::min(groups, max_groups);
  for (std::size_t k = 0; k < shown; ++k)
    chosen.push_back(order[shown == 1 ? 0 : k * (groups - 1) / (shown - 1)]);
  std::vector<std::vector<std::size_t>> rows(groups);
  for (std::size_t i = 0; i < n; ++i) rows[fit.row_groups()[i]].push_back(i);
  const auto [ymin, ymax] = std::ranges::minmax(fit.response());
  const double ypad = 0.05 * std::max(ymax - ymin, 1e-12), ylo = ymin - ypad, yhi = ymax + ypad;
  const auto [tlo, thi] = std::ranges::minmax(time);
  std::vector<RPlot> panels;
  for (auto g : chosen) {
    auto r = rows[g];
    std::ranges::stable_sort(r, [&](auto a, auto b) { return time[a] < time[b]; });
    std::vector<double> t, y, cond, marg;
    for (auto i : r) t.push_back(time[i]), y.push_back(fit.response()[i]), cond.push_back(fit.fitted_values()[i]), marg.push_back(marginal[i]);
    auto p = RPlot::create();
    p.lines(t, marg, kGrey, 1.6).lines(t, cond, kBlue, 2.2).points(t, y, kInk, 4.0);
    p.x_limits(tlo, thi).y_limits(ylo, yhi);
    p.title(fit.group_labels()[g]).x_label(time_name).y_label("Response");
    panels.push_back(std::move(p));
  }
  const std::size_t cols = std::min<std::size_t>(4, panels.size()), nrows = (panels.size() + cols - 1) / cols;
  auto layout = RLayout::create(nrows, cols);
  for (const auto& p : panels) layout.add(p);
  layout.title("Observations (black), group fit with random effects (blue) and population fit (grey)");
  layout.size(300 * cols, 280 * nrows + 40).fit_panels();
  return layout;
}

RPlot plot_shrinkage(const LMM& fit) {
  const auto ls = fit.group_least_squares_effects();
  const auto& modes = fit.random_effects();
  const auto& names = fit.random_effect_names();
  const std::size_t groups = modes.size();
  auto p = RPlot::create();
  std::size_t drawn = 0;
  if (names.size() == 1) {
    std::vector<double> a, b;
    for (std::size_t g = 0; g < groups; ++g)
      if (std::isfinite(ls[g][0])) a.push_back(ls[g][0]), b.push_back(modes[g][0]), ++drawn;
    std::vector<double> one(a.size(), 1.0), zero(a.size(), 0.0);
    p.segments(a, one, b, zero, kLight, 1.2);
    p.points(a, one, "unpooled least squares", kRed, 5.0).points(b, zero, "conditional mode", kBlue, 5.0);
    p.y_ticks({0, 1}, {"mode", "unpooled"}).y_limits(-0.4, 1.6);
    p.x_label(names[0]);
  } else {
    std::vector<double> ax, ay, bx, by;
    for (std::size_t g = 0; g < groups; ++g)
      if (std::isfinite(ls[g][0]) && std::isfinite(ls[g][1]))
        ax.push_back(ls[g][0]), ay.push_back(ls[g][1]), bx.push_back(modes[g][0]), by.push_back(modes[g][1]), ++drawn;
    p.segments(ax, ay, bx, by, kLight, 1.2);
    p.points(ax, ay, "unpooled least squares", kRed, 5.0).points(bx, by, "conditional mode", kBlue, 5.0);
    // Contour of the fitted random-effect distribution at 1.5 SD (about 68% of groups).
    const auto& cov = fit.random_effect_covariance();
    const double s0 = std::sqrt(cov(0, 0)), s1 = std::sqrt(cov(1, 1)), rho = cov(0, 1) / (s0 * s1);
    std::vector<double> ex, ey;
    for (int k = 0; k <= 100; ++k) {
      const double t = 2 * std::numbers::pi * k / 100.0, c = std::cos(t), s = std::sin(t);
      ex.push_back(1.5 * s0 * c);
      ey.push_back(1.5 * s1 * (rho * c + std::sqrt(std::max(0.0, 1 - rho * rho)) * s));
    }
    p.line(ex, ey, "fitted distribution (1.5 SD)", kGrey, 1.4);
    p.x_label(names[0]).y_label(names[1]);
  }
  p.title("Shrinkage of the group estimates")
      .subtitle(std::format("{} groups; each unpooled estimate is pulled towards zero", drawn)).size(720, 480);
  return p;
}

RLayout plot_mixed_residuals(const LMM& fit) {
  const auto& y = fit.response();
  const auto marginal = fit.marginal_fitted_values();
  std::vector<double> mres(y.size());
  for (std::size_t i = 0; i < y.size(); ++i) mres[i] = y[i] - marginal[i];
  const auto zero_line = [](RPlot& p, const std::vector<double>& x) {
    const auto [a, b] = std::ranges::minmax(x);
    p.lines({a, b}, {0, 0}, kGrey, 1.2);
  };
  auto a = RPlot::create();
  zero_line(a, fit.fitted_values());
  a.points(fit.fitted_values(), fit.residuals(), kPoint, 4.0);
  a.title("Conditional").subtitle("includes the random effects").x_label("Fitted value").y_label("Residual");
  auto b = RPlot::create();
  zero_line(b, marginal);
  b.points(marginal, mres, kPoint, 4.0);
  b.title("Marginal").subtitle("population fit only").x_label("Population fitted value").y_label("Residual");
  // Conditional residuals by group, groups sorted by median.
  const std::size_t groups = fit.group_labels().size();
  std::vector<std::vector<double>> by(groups);
  for (std::size_t i = 0; i < y.size(); ++i) by[fit.row_groups()[i]].push_back(fit.residuals()[i]);
  std::vector<std::size_t> order(groups);
  std::iota(order.begin(), order.end(), 0);
  std::vector<double> med(groups);
  for (std::size_t g = 0; g < groups; ++g) med[g] = by[g].empty() ? 0.0 : quantile_of(by[g], 0.5);
  std::ranges::stable_sort(order, [&](auto u, auto v) { return med[u] < med[v]; });
  auto c = RPlot::create();
  std::vector<std::string> labels;
  std::vector<double> w0, wy, w1, m0, my0, m1, my1;
  const RGBA fill{96, 165, 250, 0.55};
  for (std::size_t k = 0; k < groups; ++k) {
    const auto& v = by[order[k]];
    const double row = static_cast<double>(labels.size());
    labels.push_back(fit.group_labels()[order[k]]);
    if (v.empty()) continue;
    const double q1 = quantile_of(v, 0.25), q3 = quantile_of(v, 0.75), md = quantile_of(v, 0.5);
    w0.push_back(std::ranges::min(v)), w1.push_back(std::ranges::max(v)), wy.push_back(row);
    c.polygon({q1, q3, q3, q1}, {row - 0.32, row - 0.32, row + 0.32, row + 0.32}, fill, true);
    m0.push_back(md), m1.push_back(md), my0.push_back(row - 0.32), my1.push_back(row + 0.32);
  }
  if (!w0.empty()) c.segments(w0, wy, w1, wy, kBlue, 1.0).segments(m0, my0, m1, my1, kInk, 2.0);
  const double rows_drawn = static_cast<double>(labels.size());
  c.lines({0, 0}, {-0.7, rows_drawn - 0.3}, kRed, 1.2);
  if (groups <= 40) {
    label_rows(c, labels);
    fit_row_labels(c, labels, true);
  } else {
    c.y_limits(-0.7, rows_drawn - 0.3);
  }
  c.title("By " + fit.group_variable()).subtitle("conditional residuals: range, quartiles and median")
      .x_label("Residual").y_label("");
  auto layout = RLayout::create(1, 3);
  layout.add(a).add(b).add(c).size(1400, std::clamp<std::size_t>(140 + 16 * groups, 440, 1200)).fit_panels();
  return layout;
}

// ---------------------------------------------------------------- variance components

namespace {

/// Profile of the deviance over theta for a single random intercept; returns the interval ends.
std::pair<double, double> theta_interval(const LMM& fit, double level) {
  const double t0 = fit.theta()[0], d0 = fit.deviance_at({t0});
  const double cut = random::chi_squared_quantile(level, 1);
  const auto excess = [&](double t) { return fit.deviance_at({t}) - d0 - cut; };
  // Lower end: zero if the deviance at theta = 0 is within the cutoff.
  double lower = 0;
  if (t0 > 0 && excess(0.0) > 0) {
    double a = 0, b = t0;
    for (int i = 0; i < 80; ++i) {
      const double m = 0.5 * (a + b);
      (excess(m) > 0 ? a : b) = m;
    }
    lower = 0.5 * (a + b);
  }
  double b = std::max(2 * t0, 0.1);
  for (int i = 0; i < 60 && excess(b) <= 0; ++i) b *= 2;
  double a = t0;
  for (int i = 0; i < 80; ++i) {
    const double m = 0.5 * (a + b);
    (excess(m) > 0 ? b : a) = m;
  }
  return {lower, 0.5 * (a + b)};
}

} // namespace

VarianceShares variance_shares(const LMM& fit, double level) {
  check_level(level, "variance_shares");
  VarianceShares out;
  out.level = level;
  const auto& cov = fit.random_effect_covariance();
  for (std::size_t k = 0; k < fit.random_effect_names().size(); ++k) {
    out.names.push_back(fit.group_variable() + ": " + fit.random_effect_names()[k]);
    out.variances.push_back(cov(k, k));
  }
  out.names.push_back("residual");
  out.variances.push_back(fit.residual_variance());
  const double total = std::accumulate(out.variances.begin(), out.variances.end(), 0.0);
  for (double v : out.variances) out.shares.push_back(v / total);
  if (fit.random_effect_names().size() == 1 && fit.has_random_intercept()) {
    const auto [lo, hi] = theta_interval(fit, level);
    const auto icc = [](double t) { return t * t / (1 + t * t); };
    out.lower = {icc(lo), 1 - icc(hi)};
    out.upper = {icc(hi), 1 - icc(lo)};
    out.method = "profile likelihood";
  } else {
    out.method = "shares at the mean of a slope's covariate are not defined; no intervals";
  }
  return out;
}

VarianceShares variance_shares(const VarianceComponentsFit& fit, const DenseMatrix<double>& fixed_design,
                               const std::vector<DenseMatrix<double>>& random_designs,
                               const std::vector<std::string>& names, std::size_t bootstrap, double level,
                               std::uint64_t seed) {
  check_level(level, "variance_shares");
  if (names.size() != random_designs.size() || fit.variances.size() != random_designs.size())
    throw std::invalid_argument("variance_shares: one name and one variance per random design");
  VarianceShares out;
  out.level = level;
  out.names = names;
  out.names.push_back("residual");
  out.variances = fit.variances;
  out.variances.push_back(fit.residual_variance);
  const auto shares_of = [](const std::vector<double>& v) {
    const double total = std::accumulate(v.begin(), v.end(), 0.0);
    std::vector<double> s;
    for (double x : v) s.push_back(x / total);
    return s;
  };
  out.shares = shares_of(out.variances);
  if (bootstrap == 0) return out;
  const std::size_t n = fixed_design.rows();
  std::mt19937_64 rng(seed);
  std::normal_distribution<double> z;
  const auto mean = fit.predict(fixed_design);
  std::vector<std::vector<double>> reps(out.shares.size());
  for (std::size_t b = 0; b < bootstrap; ++b) {
    std::vector<double> y(mean);
    for (std::size_t k = 0; k < random_designs.size(); ++k) {
      const auto& zk = random_designs[k];
      if (zk.rows() != n) throw std::invalid_argument("variance_shares: random designs must match the fixed design");
      std::vector<double> u(zk.cols());
      for (auto& v : u) v = std::sqrt(fit.variances[k]) * z(rng);
      for (std::size_t i = 0; i < n; ++i)
        for (std::size_t c = 0; c < zk.cols(); ++c) y[i] += zk(i, c) * u[c];
    }
    for (auto& v : y) v += std::sqrt(fit.residual_variance) * z(rng);
    try {
      const auto again = fit_variance_components(fixed_design, y, random_designs, {.reml = fit.reml});
      auto v = again.variances;
      v.push_back(again.residual_variance);
      const auto s = shares_of(v);
      for (std::size_t k = 0; k < s.size(); ++k) reps[k].push_back(s[k]);
    } catch (const std::exception&) {
      // A failed refit is skipped; the interval uses the successful replicates.
    }
  }
  if (reps.front().size() < 10) return out;
  for (const auto& r : reps) {
    out.lower.push_back(quantile_of(r, (1 - level) / 2));
    out.upper.push_back(quantile_of(r, (1 + level) / 2));
  }
  out.method = std::format("parametric bootstrap, {} replicates", reps.front().size());
  return out;
}

RPlot plot_variance_components(const VarianceShares& v) {
  const std::size_t m = v.shares.size();
  if (m == 0 || v.names.size() != m) throw std::invalid_argument("plot_variance_components: no components");
  const bool intervals = v.lower.size() == m && v.upper.size() == m;
  auto p = RPlot::create();
  std::vector<double> rev(v.shares.rbegin(), v.shares.rend());
  std::vector<std::string> labels(v.names.rbegin(), v.names.rend());
  std::vector<RGBA> colors;
  for (std::size_t k = 0; k < m; ++k) colors.push_back(k == 0 ? kGrey : graphics::class_color(m - 1 - k));
  hbars(p, rev, colors);
  if (intervals) {
    std::vector<double> lo(v.lower.rbegin(), v.lower.rend()), hi(v.upper.rbegin(), v.upper.rend()), y(m);
    std::iota(y.begin(), y.end(), 0.0);
    p.segments(lo, y, hi, y, kInk, 2.0);
  }
  for (std::size_t k = 0; k < m; ++k)
    p.text(std::max(rev[k], intervals ? v.upper[m - 1 - k] : 0.0) + 0.04, static_cast<double>(k),
           std::format("{:.0f}%", 100 * rev[k]), kInk, 11);
  label_rows(p, labels);
  fit_row_labels(p, labels, true);
  p.x_limits(0, 1.12).x_label("Share of total variance").y_label("");
  std::string sub;
  if (m == 2)
    sub = intervals ? std::format("intraclass correlation {} [{}, {}]", num(v.shares[0]), num(v.lower[0]), num(v.upper[0]))
                    : std::format("intraclass correlation {}", num(v.shares[0]));
  if (!v.method.empty()) sub += (sub.empty() ? "" : "; ") + v.method;
  p.title("Variance components").subtitle(sub).size(720, 140 + 70 * m);
  return p;
}

// ---------------------------------------------------------------- covariance structures

RLayout plot_covariance_structure(const DenseMatrix<double>& covariance, const std::vector<std::string>& labels,
                                  const std::string& title) {
  const std::size_t k = covariance.rows();
  if (covariance.cols() != k || k == 0) throw std::invalid_argument("plot_covariance_structure: the matrix must be square");
  if (!labels.empty() && labels.size() != k) throw std::invalid_argument("plot_covariance_structure: one label per row");
  std::vector<std::string> names = labels;
  if (names.empty())
    for (std::size_t i = 0; i < k; ++i) names.push_back(std::to_string(i + 1));
  std::vector<std::vector<double>> cov(k, std::vector<double>(k)), cor(k, std::vector<double>(k));
  double top = 0;
  for (std::size_t i = 0; i < k; ++i) {
    if (!(covariance(i, i) > 0)) throw std::invalid_argument("plot_covariance_structure: variances must be positive");
    for (std::size_t j = 0; j < k; ++j) {
      cov[i][j] = covariance(i, j);
      cor[i][j] = covariance(i, j) / std::sqrt(covariance(i, i) * covariance(j, j));
      top = std::max(top, std::abs(cov[i][j]));
    }
  }
  auto a = RPlot::create();
  graphics::add_heatmap(a, cov, {.row_labels = names, .col_labels = names,
                                 .scale = graphics::ColorScale::sequential(std::min(0.0, -top * 0.0), top),
                                 .show_values = k <= 8, .color_bar_label = "covariance"});
  a.title(title + " covariance").x_label("").y_label("");
  auto b = RPlot::create();
  auto blue_positive = graphics::diverging_colors(255);
  std::ranges::reverse(blue_positive);
  graphics::add_heatmap(b, cor, {.row_labels = names, .col_labels = names,
                                 .scale = graphics::ColorScale::diverging(-1, 1, 0, blue_positive),
                                 .show_values = k <= 8, .color_bar_label = "correlation"});
  b.title(title + " correlation").x_label("").y_label("");
  auto layout = RLayout::create(1, 2);
  layout.add(a).add(b).size(1150, 500).fit_panels();
  return layout;
}

// ---------------------------------------------------------------- means over time

MeansOverTime mmrm_cell_means(const MMRMFit& fit, const std::vector<std::string>& arms,
                              const std::vector<std::string>& visits, std::size_t reference) {
  const std::size_t a = arms.size(), v = visits.size();
  if (a == 0 || v == 0 || fit.coefficients.size() != a * v || fit.covariance.rows() != a * v || reference >= a)
    throw std::invalid_argument("mmrm_cell_means: the fit needs one coefficient per arm × visit cell");
  MeansOverTime out{arms, visits, {}, {}, reference, {}, {}};
  out.means.assign(a, std::vector<double>(v));
  out.se = out.difference = out.difference_se = out.means;
  for (std::size_t i = 0; i < a; ++i)
    for (std::size_t t = 0; t < v; ++t) {
      const std::size_t c = i * v + t, r = reference * v + t;
      out.means[i][t] = fit.coefficients[c];
      out.se[i][t] = std::sqrt(fit.covariance(c, c));
      out.difference[i][t] = fit.coefficients[c] - fit.coefficients[r];
      out.difference_se[i][t] =
          std::sqrt(std::max(0.0, fit.covariance(c, c) + fit.covariance(r, r) - 2 * fit.covariance(c, r)));
    }
  return out;
}

RLayout plot_means_over_time(const MeansOverTime& m, double level) {
  check_level(level, "plot_means_over_time");
  const std::size_t a = m.arms.size(), v = m.visits.size();
  if (a == 0 || v == 0 || m.means.size() != a || m.se.size() != a || m.difference.size() != a ||
      m.difference_se.size() != a || m.reference >= a)
    throw std::invalid_argument("plot_means_over_time: inconsistent shapes");
  const double z = random::normal_quantile((1 + level) / 2);
  std::vector<double> at(v);
  std::iota(at.begin(), at.end(), 0.0);
  auto means = RPlot::create();
  auto diff = RPlot::create();
  diff.lines({-0.3, static_cast<double>(v) - 0.7}, {0, 0}, kGrey, 1.2);
  const double dodge = a > 1 ? 0.12 / static_cast<double>(a - 1) : 0.0;
  for (std::size_t i = 0; i < a; ++i) {
    if (m.means[i].size() != v || m.se[i].size() != v) throw std::invalid_argument("plot_means_over_time: inconsistent shapes");
    const auto color = graphics::class_color(i);
    std::vector<double> x(v), lo(v), hi(v);
    for (std::size_t t = 0; t < v; ++t) {
      x[t] = at[t] + (static_cast<double>(i) - 0.5 * static_cast<double>(a - 1)) * dodge;
      lo[t] = m.means[i][t] - z * m.se[i][t], hi[t] = m.means[i][t] + z * m.se[i][t];
    }
    means.segments(x, lo, x, hi, color, 1.8).line(x, m.means[i], m.arms[i], color, 2.2).points(x, m.means[i], color, 5.0);
    if (i == m.reference) continue;
    std::vector<double> d(v), dlo(v), dhi(v);
    for (std::size_t t = 0; t < v; ++t) {
      d[t] = m.difference[i][t];
      dlo[t] = d[t] - z * m.difference_se[i][t], dhi[t] = d[t] + z * m.difference_se[i][t];
    }
    diff.segments(x, dlo, x, dhi, color, 1.8).line(x, d, std::format("{} − {}", m.arms[i], m.arms[m.reference]), color, 2.2)
        .points(x, d, color, 5.0);
  }
  means.x_ticks(at, m.visits).x_limits(-0.3, static_cast<double>(v) - 0.7);
  means.title("Adjusted means").subtitle(std::format("{:.0f}% intervals", 100 * level)).x_label("Visit").y_label("Mean");
  diff.x_ticks(at, m.visits).x_limits(-0.3, static_cast<double>(v) - 0.7);
  diff.title("Difference from " + m.arms[m.reference]).subtitle(std::format("{:.0f}% intervals", 100 * level))
      .x_label("Visit").y_label("Difference in means");
  auto layout = RLayout::create(1, 2);
  layout.add(means).add(diff).size(1150, 460).fit_panels();
  return layout;
}

// ---------------------------------------------------------------- profile zeta

namespace {

/// Minimizes the deviance over the free parameters (those not in @p fixed) by cyclic golden-section
/// search, starting from @p theta. Diagonal entries of Lambda are kept nonnegative.
double profile_min(const LMM& fit, std::vector<double>& theta, const std::vector<bool>& fixed,
                   const std::vector<bool>& diagonal, const std::vector<double>& span) {
  double best = fit.deviance_at(theta);
  for (int sweep = 0; sweep < 4; ++sweep) {
    for (std::size_t j = 0; j < theta.size(); ++j) {
      if (fixed[j]) continue;
      double a = theta[j] - span[j], b = theta[j] + span[j];
      if (diagonal[j]) a = std::max(a, 0.0);
      const double phi = (std::sqrt(5.0) - 1) / 2;
      const auto f = [&](double v) {
        auto t = theta;
        t[j] = v;
        return fit.deviance_at(t);
      };
      double c = b - phi * (b - a), d = a + phi * (b - a), fc = f(c), fd = f(d);
      for (int it = 0; it < 40; ++it) {
        if (fc < fd) b = d, d = c, fd = fc, c = b - phi * (b - a), fc = f(c);
        else a = c, c = d, fc = fd, d = a + phi * (b - a), fd = f(d);
      }
      const double v = 0.5 * (a + b), fv = f(v);
      if (fv < best) best = fv, theta[j] = v;
    }
  }
  return best;
}

} // namespace

ZetaProfile profile_lmm(const LMM& fit, std::size_t points, std::size_t pair_points) {
  if (points < 5) throw std::invalid_argument("profile_lmm: need at least five points");
  const auto est = fit.theta();
  const std::size_t p = est.size(), q = fit.random_effect_names().size();
  std::vector<bool> diagonal(p, false);
  std::vector<std::string> names;
  for (std::size_t i = 0, k = 0; i < q; ++i)
    for (std::size_t j = 0; j <= i; ++j, ++k) {
      diagonal[k] = i == j;
      names.push_back(q == 1 ? "theta (sd ratio)" : std::format("theta[{},{}]", i + 1, j + 1));
    }
  const double d0 = fit.deviance_at(est);
  std::vector<double> span(p);
  for (std::size_t j = 0; j < p; ++j) span[j] = std::max(0.5, 2 * std::abs(est[j]));
  ZetaProfile out{names, est, {}, {}, {}};
  // Range of each parameter: step out until the root deviance reaches 3 (or the boundary).
  std::vector<std::pair<double, double>> range(p);
  for (std::size_t j = 0; j < p; ++j) {
    std::vector<bool> fixed(p, false);
    fixed[j] = true;
    const auto root_at = [&](double v) {
      auto t = est;
      t[j] = v;
      return std::sqrt(std::max(0.0, profile_min(fit, t, fixed, diagonal, span) - d0));
    };
    const double step = std::max(0.02, 0.25 * std::abs(est[j]));
    double hi = est[j];
    for (int k = 0; k < 40 && root_at(hi) < 3; ++k) hi += step * (1 + k);
    double lo = est[j];
    for (int k = 0; k < 40; ++k) {
      if (diagonal[j] && lo <= 0) { lo = 0; break; }
      if (root_at(lo) >= 3) break;
      lo -= step * (1 + k);
      if (diagonal[j]) lo = std::max(lo, 0.0);
    }
    range[j] = {lo, hi};
    std::vector<double> grid, zeta;
    for (std::size_t k = 0; k < points; ++k) {
      const double v = lo + (hi - lo) * static_cast<double>(k) / static_cast<double>(points - 1);
      grid.push_back(v);
      zeta.push_back((v < est[j] ? -1.0 : 1.0) * root_at(v));
    }
    out.values.push_back(std::move(grid));
    out.zeta.push_back(std::move(zeta));
  }
  if (pair_points >= 3)
    for (std::size_t i = 0; i < p; ++i)
      for (std::size_t j = i + 1; j < p; ++j) {
        ZetaProfile::Pair pair{i, j, {}, {}, {}};
        for (std::size_t k = 0; k < pair_points; ++k) {
          const double t = static_cast<double>(k) / static_cast<double>(pair_points - 1);
          pair.x.push_back(range[i].first + t * (range[i].second - range[i].first));
          pair.y.push_back(range[j].first + t * (range[j].second - range[j].first));
        }
        std::vector<bool> fixed(p, false);
        fixed[i] = fixed[j] = true;
        pair.root.assign(pair_points, std::vector<double>(pair_points));
        for (std::size_t a = 0; a < pair_points; ++a)
          for (std::size_t b = 0; b < pair_points; ++b) {
            auto t = est;
            t[i] = pair.x[a], t[j] = pair.y[b];
            double d;
            try {
              d = profile_min(fit, t, fixed, diagonal, span);
            } catch (const std::exception&) {
              d = std::numeric_limits<double>::infinity();
            }
            pair.root[a][b] = std::sqrt(std::max(0.0, d - d0));
          }
        out.pairs.push_back(std::move(pair));
      }
  return out;
}

RLayout plot_zeta(const ZetaProfile& z) {
  const std::size_t p = z.names.size();
  if (p == 0 || z.values.size() != p || z.zeta.size() != p) throw std::invalid_argument("plot_zeta: empty profile");
  std::vector<RPlot> panels;
  const double z95 = random::normal_quantile(0.975);
  for (std::size_t j = 0; j < p; ++j) {
    auto plot = RPlot::create();
    const auto& x = z.values[j];
    const auto& y = z.zeta[j];
    // Straight line through the estimate with the slope of zeta at the estimate (the quadratic approximation).
    std::size_t k = 0;
    while (k + 1 < x.size() && x[k + 1] <= z.estimates[j]) ++k;
    const std::size_t k2 = std::min(k + 1, x.size() - 1), k1 = k2 >= 1 ? k2 - 1 : 0;
    const double slope = x[k2] > x[k1] ? (y[k2] - y[k1]) / (x[k2] - x[k1]) : 0.0;
    const double lo = std::ranges::min(x), hi = std::ranges::max(x), cap = 3.2;
    double qlo = lo, qhi = hi;
    if (slope > 0) qlo = std::max(lo, z.estimates[j] - cap / slope), qhi = std::min(hi, z.estimates[j] + cap / slope);
    plot.lines({qlo, qhi}, {slope * (qlo - z.estimates[j]), slope * (qhi - z.estimates[j])}, kLight, 1.4);
    std::vector<double> cx, cy;
    for (std::size_t k = 0; k < x.size(); ++k)
      if (std::abs(y[k]) <= cap) cx.push_back(x[k]), cy.push_back(y[k]);
    const double left = cx.empty() ? lo : std::min(cx.front(), qlo), right = cx.empty() ? hi : std::max(cx.back(), qhi);
    plot.segments({left, left}, {z95, -z95}, {right, right}, {z95, -z95}, kRed, 1.2);
    plot.lines(cx, cy, kBlue, 2.4);
    if (cx.size() >= 2) plot.x_limits(std::min(cx.front(), qlo), std::max(cx.back(), qhi));
    plot.y_limits(-3.2, 3.2);
    plot.title(z.names[j]).subtitle("grey: quadratic approximation; red: 95% limits")
        .x_label(z.names[j]).y_label("zeta");
    panels.push_back(std::move(plot));
  }
  const std::vector<double> joint{0.5, 0.8, 0.9, 0.95, 0.99};
  for (const auto& pair : z.pairs) {
    auto plot = RPlot::create();
    for (std::size_t k = 0; k < joint.size(); ++k)
      plot.contour(pair.x, pair.y, pair.root, std::sqrt(random::chi_squared_quantile(joint[k], 2)),
                   RGBA{37, 99, 235, 0.35 + 0.13 * static_cast<double>(k)}, 1.6);
    plot.points({z.estimates[pair.first]}, {z.estimates[pair.second]}, kRed, 6.0);
    plot.x_limits(pair.x.front(), pair.x.back()).y_limits(pair.y.front(), pair.y.back());
    plot.title(std::format("{} and {}", z.names[pair.first], z.names[pair.second]))
        .subtitle("joint 50, 80, 90, 95, 99% regions").x_label(z.names[pair.first]).y_label(z.names[pair.second]);
    panels.push_back(std::move(plot));
  }
  return grid_layout(panels, 420, 380);
}

// ---------------------------------------------------------------- panels and repeated measures

RLayout plot_panel_effects(const PanelFixedEffectsFit& fit, const std::vector<double>& outcome,
                           const DenseMatrix<double>& predictors, const std::vector<std::int64_t>& unit,
                           const std::vector<std::string>& names) {
  const std::size_t n = outcome.size();
  if (predictors.rows() != n || unit.size() != n || names.size() != predictors.cols() + 1)
    throw std::invalid_argument("plot_panel_effects: sizes of the outcome, predictors, units and names differ");
  const std::size_t m = fit.unit_effects.size();
  std::vector<std::size_t> order(m);
  std::iota(order.begin(), order.end(), 0);
  std::ranges::stable_sort(order, [&](auto a, auto b) { return fit.unit_effects[a] < fit.unit_effects[b]; });
  auto effects = RPlot::create();
  std::vector<double> x, y;
  std::vector<std::string> labels;
  for (std::size_t r = 0; r < m; ++r)
    x.push_back(fit.unit_effects[order[r]]), y.push_back(static_cast<double>(r)),
        labels.push_back(std::to_string(fit.unit_levels[order[r]]));
  effects.points(x, y, kBlue, 5.0);
  if (m <= 40) {
    label_rows(effects, labels);
    fit_row_labels(effects, labels, true);
  } else {
    effects.y_label("Unit (sorted)");
  }
  double mean = 0, sd = 0;
  for (double v : x) mean += v / static_cast<double>(m);
  for (double v : x) sd += (v - mean) * (v - mean) / static_cast<double>(std::max<std::size_t>(m - 1, 1));
  effects.title("Unit effects").subtitle(std::format("{} units; SD {}", m, num(std::sqrt(sd))))
      .x_label("Estimated unit intercept").y_label("");
  // Within and between standard deviations of each variable.
  std::map<std::int64_t, std::vector<std::size_t>> rows;
  for (std::size_t i = 0; i < n; ++i) rows[unit[i]].push_back(i);
  std::vector<double> within, between;
  for (std::size_t c = 0; c <= predictors.cols(); ++c) {
    const auto value = [&](std::size_t i) { return c == 0 ? outcome[i] : predictors(i, c - 1); };
    double grand = 0;
    for (std::size_t i = 0; i < n; ++i) grand += value(i) / static_cast<double>(n);
    double ssw = 0, ssb = 0;
    for (const auto& [u, r] : rows) {
      double um = 0;
      for (auto i : r) um += value(i) / static_cast<double>(r.size());
      ssb += (um - grand) * (um - grand);
      for (auto i : r) ssw += (value(i) - um) * (value(i) - um);
    }
    within.push_back(std::sqrt(ssw / static_cast<double>(n - rows.size() > 0 ? n - rows.size() : 1)));
    between.push_back(std::sqrt(ssb / static_cast<double>(rows.size() > 1 ? rows.size() - 1 : 1)));
  }
  auto var = RPlot::create();
  const std::size_t k = names.size();
  for (std::size_t c = 0; c < k; ++c) {
    const double yy = static_cast<double>(k - 1 - c);
    var.polygon({0, between[c], between[c], 0}, {yy + 0.02, yy + 0.02, yy + 0.36, yy + 0.36}, kGrey, true);
    var.polygon({0, within[c], within[c], 0}, {yy - 0.36, yy - 0.36, yy - 0.02, yy - 0.02}, kBlue, true);
  }
  std::vector<std::string> vlabels(names.rbegin(), names.rend());
  label_rows(var, vlabels);
  fit_row_labels(var, vlabels, true);
  var.y_limits(-0.7, static_cast<double>(k) + 0.2);
  var.legend({"between units", "within units"}, {kGrey, kBlue});
  var.title("Within and between variation").subtitle("unit effects absorb the between-unit variation")
      .x_label("Standard deviation").y_label("");
  auto layout = RLayout::create(1, 2);
  layout.add(effects).add(var).size(1150, std::clamp<std::size_t>(140 + 14 * m, 420, 1200)).fit_panels();
  return layout;
}

RLayout plot_repeated_measures(const DenseMatrix<double>& response, const std::vector<std::string>& conditions,
                               double level) {
  check_level(level, "plot_repeated_measures");
  const std::size_t n = response.rows(), k = response.cols();
  if (n < 2 || k < 2 || conditions.size() != k)
    throw std::invalid_argument("plot_repeated_measures: need two or more subjects and one name per condition");
  std::vector<double> at(k);
  std::iota(at.begin(), at.end(), 0.0);
  auto subjects = RPlot::create();
  for (std::size_t i = 0; i < n; ++i) {
    std::vector<double> y(k);
    for (std::size_t j = 0; j < k; ++j) y[j] = response(i, j);
    subjects.lines(at, y, RGBA{107, 114, 128, 0.45}, 1.2);
  }
  // Cousineau normalisation with Morey's correction.
  double grand = 0;
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < k; ++j) grand += response(i, j) / static_cast<double>(n * k);
  std::vector<double> means(k, 0.0), half(k, 0.0);
  std::vector<std::vector<double>> norm(k, std::vector<double>(n));
  for (std::size_t i = 0; i < n; ++i) {
    double subject = 0;
    for (std::size_t j = 0; j < k; ++j) subject += response(i, j) / static_cast<double>(k);
    for (std::size_t j = 0; j < k; ++j) norm[j][i] = response(i, j) - subject + grand;
  }
  const double t = random::student_t_quantile((1 + level) / 2, static_cast<double>(n - 1));
  const double morey = std::sqrt(static_cast<double>(k) / static_cast<double>(k - 1));
  for (std::size_t j = 0; j < k; ++j) {
    for (std::size_t i = 0; i < n; ++i) means[j] += response(i, j) / static_cast<double>(n);
    double m = 0, v = 0;
    for (double x : norm[j]) m += x / static_cast<double>(n);
    for (double x : norm[j]) v += (x - m) * (x - m) / static_cast<double>(n - 1);
    half[j] = t * morey * std::sqrt(v / static_cast<double>(n));
  }
  subjects.lines(at, means, kInk, 2.6);
  subjects.x_ticks(at, conditions).x_limits(-0.3, static_cast<double>(k) - 0.7);
  subjects.title("Subject profiles").subtitle(std::format("{} subjects; black: condition means", n))
      .x_label("Condition").y_label("Response");
  auto ci = RPlot::create();
  std::vector<double> lo(k), hi(k);
  for (std::size_t j = 0; j < k; ++j) lo[j] = means[j] - half[j], hi[j] = means[j] + half[j];
  ci.segments(at, lo, at, hi, kBlue, 2.0).lines(at, means, kBlue, 2.2).points(at, means, kBlue, 6.0);
  ci.x_ticks(at, conditions).x_limits(-0.3, static_cast<double>(k) - 0.7);
  std::string sub = std::format("{:.0f}% within-subject intervals (Cousineau–Morey)", 100 * level);
  try {
    const auto test = repeated_measures_anova(response);
    const double pv = test.greenhouse_geisser.p_value;
    sub += std::format("; GG epsilon {:.2f}, p = {}", test.greenhouse_geisser.epsilon,
                       pv < 1e-4 ? std::string("< 0.0001") : pv < 0.01 ? std::format("{:.2g}", pv) : std::format("{:.3f}", pv));
  } catch (const std::exception&) {
  }
  ci.title("Condition means").subtitle(sub).x_label("Condition").y_label("Mean response");
  auto layout = RLayout::create(1, 2);
  layout.add(subjects).add(ci).size(1150, 460).fit_panels();
  return layout;
}

} // namespace datamunge::stats
