/// @file control_chart_rules.cpp
/// @brief Run rules, T² decomposition and their plots.

#include <datamunge/stats/control_chart_rules.hpp>

#include <datamunge/linalg/cholesky.hpp>
#include <datamunge/random/distributions.hpp>

#include "model_plot_helpers.hpp"

#include <algorithm>
#include <cmath>
#include <format>
#include <map>
#include <set>
#include <stdexcept>

namespace datamunge::stats {

using graphics::RGBA;
using graphics::RPlot;
using namespace plot_detail;

namespace {

/// Signed zone distance of a point in sigma units.
double zscore(const ControlChartPoint& p, double k) {
  const double up = (p.upper - p.center) / k, down = (p.center - p.lower) / k;
  if (p.value >= p.center) return up > 0 ? (p.value - p.center) / up : (p.value > p.center ? 1e9 : 0.0);
  return down > 0 ? (p.value - p.center) / down : -1e9;
}

/// log det and inverse quadratic form via Cholesky (positive definite).
double quad_form(const std::vector<double>& d, const linalg::DenseMatrix<double>& s) {
  const auto f = linalg::cholesky(s);
  if (!f.ok) throw std::invalid_argument("t2_decomposition: covariance must be positive definite");
  const auto z = f.solve(d);
  double q = 0;
  for (std::size_t i = 0; i < d.size(); ++i) q += d[i] * z[i];
  return q;
}

} // namespace

std::vector<RuleViolation> run_rule_violations(const ControlChart& chart, RuleSet rules, double sigma_multiplier) {
  if (!(sigma_multiplier > 0) || !std::isfinite(sigma_multiplier))
    throw std::invalid_argument("run_rule_violations: sigma multiplier must be positive");
  const auto& pts = chart.points;
  const std::size_t n = pts.size();
  std::vector<double> z(n);
  for (std::size_t i = 0; i < n; ++i) {
    if (!(pts[i].lower <= pts[i].center && pts[i].center <= pts[i].upper))
      throw std::invalid_argument("run_rule_violations: limits must bracket the centre line");
    z[i] = zscore(pts[i], sigma_multiplier);
  }
  const bool nelson = rules == RuleSet::nelson;
  std::set<std::pair<std::size_t, int>> found;
  const auto add = [&](std::size_t i, RunRule r) { found.insert({i, static_cast<int>(r)}); };
  const auto side = [&](std::size_t i) { return z[i] > 0 ? 1 : z[i] < 0 ? -1 : 0; };
  for (std::size_t i = 0; i < n; ++i) {
    if (pts[i].outside) add(i, RunRule::beyond_limits);
    // k of the last m points beyond `zone` sigma on the same side as point i.
    const auto k_of_m = [&](std::size_t k, std::size_t m, double zone) {
      if (i + 1 < m) return false;
      for (int s : {1, -1}) {
        if (s * z[i] <= zone) continue;  // the completing point must itself be in the zone
        std::size_t c = 0;
        for (std::size_t j = i + 1 - m; j <= i; ++j) c += s * z[j] > zone;
        if (c >= k) return true;
      }
      return false;
    };
    if (k_of_m(2, 3, 2.0)) add(i, RunRule::two_of_three_a);
    if (k_of_m(4, 5, 1.0)) add(i, RunRule::four_of_five_b);
    const auto same_side_run = [&](std::size_t len) {
      if (i + 1 < len || side(i) == 0) return false;
      for (std::size_t j = i + 1 - len; j <= i; ++j)
        if (side(j) != side(i)) return false;
      return true;
    };
    if (nelson) {
      if (same_side_run(9)) add(i, RunRule::nine_same_side);
      if (i >= 5) {
        bool inc = true, dec = true;
        for (std::size_t j = i - 4; j <= i; ++j) inc = inc && pts[j].value > pts[j - 1].value, dec = dec && pts[j].value < pts[j - 1].value;
        if (inc || dec) add(i, RunRule::six_trend);
      }
      if (i >= 13) {
        bool alt = true;
        for (std::size_t j = i - 11; j <= i && alt; ++j) {
          const double a = pts[j - 1].value - pts[j - 2].value, b = pts[j].value - pts[j - 1].value;
          alt = a * b < 0;
        }
        if (alt) add(i, RunRule::fourteen_alternating);
      }
      if (i >= 14) {
        bool inside = true;
        for (std::size_t j = i - 14; j <= i; ++j) inside = inside && std::abs(z[j]) < 1;
        if (inside) add(i, RunRule::fifteen_c);
      }
      if (i >= 7) {
        bool outside = true;
        for (std::size_t j = i - 7; j <= i; ++j) outside = outside && std::abs(z[j]) > 1;
        if (outside) add(i, RunRule::eight_outside_c);
      }
    } else if (same_side_run(8)) {
      add(i, RunRule::eight_same_side);
    }
  }
  std::vector<RuleViolation> out;
  for (const auto& [i, r] : found) out.push_back({i, static_cast<RunRule>(r)});
  return out;
}

RPlot plot_run_rules(const ControlChart& chart, RuleSet rules, double sigma_multiplier) {
  if (chart.points.empty()) throw std::invalid_argument("plot_run_rules: empty chart");
  const auto v = run_rule_violations(chart, rules, sigma_multiplier);
  const auto& pts = chart.points;
  std::vector<double> x, y, c, lo, hi;
  std::vector<std::vector<double>> zones(4);
  const double k = sigma_multiplier;
  for (const auto& p : pts) {
    x.push_back(static_cast<double>(p.index)), y.push_back(p.value), c.push_back(p.center), lo.push_back(p.lower), hi.push_back(p.upper);
    const double up = (p.upper - p.center) / k, down = (p.center - p.lower) / k;
    zones[0].push_back(p.center + up), zones[1].push_back(p.center + 2 * up);
    zones[2].push_back(p.center - down), zones[3].push_back(p.center - 2 * down);
  }
  auto plot = RPlot::create();
  plot.lines(x, hi, "control limits", kRed, 1.6).lines(x, lo, kRed, 1.6).lines(x, c, "centre", kInk, 1.2);
  for (const auto& zl : zones) plot.lines(x, zl, RGBA{148, 163, 184, 0.8}, 0.8);
  plot.lines(x, y, kGrey, 1.2).points(x, y, kBlue, 4);
  std::map<std::size_t, std::string> labels;
  std::set<int> used;
  for (const auto& r : v) {
    auto& s = labels[r.position];
    s += (s.empty() ? "" : ",") + std::format("{}", static_cast<int>(r.rule) == 9 ? std::string("8s") : std::format("{}", static_cast<int>(r.rule)));
    used.insert(static_cast<int>(r.rule));
  }
  double ylo = *std::ranges::min_element(lo), yhi = *std::ranges::max_element(hi);
  for (double t : y) ylo = std::min(ylo, t), yhi = std::max(yhi, t);
  const double span = yhi - ylo;
  std::vector<double> sx, sy;
  for (const auto& [i, s] : labels) {
    sx.push_back(x[i]), sy.push_back(y[i]);
    plot.text(x[i], y[i] + 0.07 * span, s, kRed, 10);
  }
  if (!sx.empty()) plot.points(sx, sy, kRed, 7);
  std::string list;
  for (int r : used) list += (list.empty() ? "" : ", ") + (r == 9 ? std::string("8 same side") : std::format("{}", r));
  plot.title(chart.title + " with run rules")
      .subtitle(std::format("{} rules: {} signalling points{}; grey: 1σ and 2σ zones", rules == RuleSet::nelson ? "Nelson" : "Western Electric",
                            labels.size(), list.empty() ? "" : " (rules " + list + ")"))
      .x_label("Sample")
      .y_label(chart.statistic)
      .y_limits(ylo - 0.05 * span, yhi + 0.25 * span);
  return plot;
}

T2Decomposition t2_decomposition(const std::vector<double>& observation, const std::vector<double>& target,
                                 const linalg::DenseMatrix<double>& covariance, double alpha) {
  const std::size_t p = target.size();
  if (p == 0 || observation.size() != p || covariance.rows() != p || covariance.cols() != p)
    throw std::invalid_argument("t2_decomposition: sizes do not match");
  if (!(alpha > 0 && alpha < 1)) throw std::invalid_argument("t2_decomposition: alpha must lie in (0, 1)");
  std::vector<double> d(p);
  for (std::size_t j = 0; j < p; ++j) d[j] = observation[j] - target[j];
  T2Decomposition out;
  out.total = quad_form(d, covariance);
  for (std::size_t j = 0; j < p; ++j) {
    if (!(covariance(j, j) > 0)) throw std::invalid_argument("t2_decomposition: covariance must be positive definite");
    out.unconditional.push_back(d[j] * d[j] / covariance(j, j));
    double without = 0;
    if (p > 1) {
      std::vector<double> dr;
      linalg::DenseMatrix<double> sr(p - 1, p - 1);
      for (std::size_t a = 0, ra = 0; a < p; ++a) {
        if (a == j) continue;
        dr.push_back(d[a]);
        for (std::size_t b = 0, rb = 0; b < p; ++b) {
          if (b == j) continue;
          sr(ra, rb++) = covariance(a, b);
        }
        ++ra;
      }
      without = quad_form(dr, sr);
    }
    out.conditional.push_back(std::max(0.0, out.total - without));
  }
  out.critical = random::chi_squared_quantile(1 - alpha, 1.0);
  out.total_critical = random::chi_squared_quantile(1 - alpha, static_cast<double>(p));
  return out;
}

RPlot plot_t2_decomposition(const T2Decomposition& dec, const std::vector<std::string>& names, const std::string& title) {
  const std::size_t p = dec.unconditional.size();
  if (p == 0 || dec.conditional.size() != p) throw std::invalid_argument("plot_t2_decomposition: empty decomposition");
  if (!names.empty() && names.size() != p) throw std::invalid_argument("plot_t2_decomposition: one name per variable");
  auto plot = RPlot::create();
  std::vector<double> pos;
  std::vector<std::string> lab;
  double top = dec.critical;
  for (std::size_t j = 0; j < p; ++j) {
    const double x0 = static_cast<double>(j);
    const double u = dec.unconditional[j], c = dec.conditional[j];
    plot.polygon({x0 - 0.36, x0 - 0.02, x0 - 0.02, x0 - 0.36}, {0, 0, u, u}, u > dec.critical ? RGBA{252, 165, 165} : RGBA{191, 219, 254}, true);
    plot.polygon({x0 + 0.02, x0 + 0.36, x0 + 0.36, x0 + 0.02}, {0, 0, c, c}, c > dec.critical ? kRed : kBlue, true);
    top = std::max({top, u, c});
    pos.push_back(x0), lab.push_back(names.empty() ? std::format("X{}", j + 1) : names[j]);
  }
  for (std::size_t j = 0; j < p; ++j) {
    const double x0 = static_cast<double>(j);
    plot.text(x0 - 0.19, dec.unconditional[j] + 0.03 * top, std::format("{:.2f}", dec.unconditional[j]), kInk, 10);
    plot.text(x0 + 0.19, dec.conditional[j] + 0.03 * top, std::format("{:.2f}", dec.conditional[j]), kInk, 10);
  }
  plot.abline_h(dec.critical, kRed, 1.4);
  plot.x_ticks(pos, lab);
  plot.title(title.empty() ? "T² decomposition" : title)
      .subtitle(std::format("T² {:.1f} (limit {:.1f}); light: alone, dark: given others; line {:.1f}", dec.total, dec.total_critical,
                            dec.critical))
      .x_label("")
      .y_label("T² term")
      .x_limits(-0.6, static_cast<double>(p) - 0.4)
      .y_limits(0, 1.15 * top);
  return plot;
}

} // namespace datamunge::stats
