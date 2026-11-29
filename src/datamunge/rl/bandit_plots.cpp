/// @file bandit_plots.cpp
/// @brief Bandit regret, pulls and per-arm bounds.

#include <datamunge/rl/bandit_plots.hpp>

#include <datamunge/plot/heatmap.hpp>

#include <algorithm>
#include <cmath>
#include <format>
#include <stdexcept>

namespace datamunge::rl {

namespace g = graphics;

namespace {
const std::vector<g::RGBA> kSeries{{37, 99, 235}, {234, 88, 12}, {22, 163, 74}, {147, 51, 234}, {219, 39, 119}, {13, 148, 136}};
}

g::RPlot plot_cumulative_regret(const std::vector<RegretCurve>& curves, const std::string& title) {
  if (curves.empty()) throw std::invalid_argument("plot_cumulative_regret: no curves");
  const std::size_t n = curves.front().regret.empty() ? 0 : curves.front().regret.front().size();
  for (const auto& c : curves) {
    if (c.regret.empty()) throw std::invalid_argument("plot_cumulative_regret: a method has no seeds");
    for (const auto& s : c.regret)
      if (s.empty() || s.size() != n) throw std::invalid_argument("plot_cumulative_regret: ragged or empty seeds");
  }
  auto p = g::RPlot::create();
  std::string sub;
  for (std::size_t k = 0; k < curves.size(); ++k) {
    const auto& seeds = curves[k].regret;
    const double m = double(seeds.size());
    std::vector<std::vector<double>> cum;
    for (const auto& s : seeds) {
      std::vector<double> c(n);
      double t = 0;
      for (std::size_t i = 0; i < n; ++i) c[i] = t += s[i];
      cum.push_back(std::move(c));
    }
    std::vector<double> x(n), mean(n), lo(n), hi(n);
    for (std::size_t i = 0; i < n; ++i) {
      double s1 = 0, s2 = 0;
      for (const auto& c : cum) s1 += c[i], s2 += c[i] * c[i];
      mean[i] = s1 / m;
      const double se = seeds.size() > 1 ? std::sqrt(std::max(0.0, (s2 - m * mean[i] * mean[i]) / (m - 1)) / m) : 0.0;
      x[i] = double(i + 1), lo[i] = mean[i] - se, hi[i] = mean[i] + se;
    }
    const auto c = kSeries[k % kSeries.size()];
    p.ribbon(x, lo, hi, g::RGBA{c.r, c.g, c.b, 0.2});
    p.lines(x, mean, curves[k].name, c, 2.0);
    sub += std::format("{}{} {}", sub.empty() ? "" : ", ", curves[k].name, g::format_value(mean.back(), 1));
  }
  p.x_label("step").y_label("cumulative regret").title(title);
  p.subtitle(std::format("after {} steps: {}", n, sub));
  return p;
}

g::RPlot plot_arm_pulls(const std::vector<std::string>& arms, const std::vector<std::pair<std::string, std::vector<double>>>& methods,
                        std::size_t best, const std::string& title) {
  if (arms.empty() || methods.empty()) throw std::invalid_argument("plot_arm_pulls: no arms or methods");
  auto p = g::RPlot::create();
  const double w = 0.8 / double(methods.size());
  for (std::size_t k = 0; k < methods.size(); ++k) {
    const auto& [name, counts] = methods[k];
    if (counts.size() != arms.size()) throw std::invalid_argument("plot_arm_pulls: one count per arm");
    double total = 0;
    for (double c : counts) {
      if (!(c >= 0) || !std::isfinite(c)) throw std::invalid_argument("plot_arm_pulls: counts must be finite and non-negative");
      total += c;
    }
    if (total <= 0) throw std::invalid_argument("plot_arm_pulls: a method has no pulls");
    std::vector<double> x, y;
    for (std::size_t a = 0; a < arms.size(); ++a) x.push_back(double(a) - 0.4 + w * (double(k) + 0.5)), y.push_back(counts[a] / total);
    p.bars(x, y, name, kSeries[k % kSeries.size()], w * 0.92);
  }
  std::vector<double> ticks;
  std::vector<std::string> labels;
  for (std::size_t a = 0; a < arms.size(); ++a) ticks.push_back(double(a)), labels.push_back(a == best ? arms[a] + "*" : arms[a]);
  p.x_ticks(ticks, labels).x_label(best < arms.size() ? "arm (* best)" : "arm").y_label("share of pulls").title(title);
  return p;
}

g::RPlot plot_arm_estimates(const std::vector<ArmEstimate>& arms, const std::string& title, const std::string& bound_label) {
  if (arms.empty()) throw std::invalid_argument("plot_arm_estimates: no arms");
  auto p = g::RPlot::create();
  std::size_t top_upper = 0, top_est = 0;
  double lo = 1e300, hi = -1e300;
  std::vector<double> ticks;
  std::vector<std::string> labels;
  for (std::size_t a = 0; a < arms.size(); ++a) {
    const auto& r = arms[a];
    if (!std::isfinite(r.estimate) || !std::isfinite(r.lower) || !std::isfinite(r.upper) || !std::isfinite(r.pulls))
      throw std::invalid_argument("plot_arm_estimates: values must be finite");
    if (r.lower > r.estimate || r.estimate > r.upper) throw std::invalid_argument("plot_arm_estimates: need lower ≤ estimate ≤ upper");
    if (r.upper > arms[top_upper].upper) top_upper = a;
    if (r.estimate > arms[top_est].estimate) top_est = a;
    lo = std::min({lo, r.lower, std::isfinite(r.true_mean) ? r.true_mean : r.lower});
    hi = std::max({hi, r.upper, std::isfinite(r.true_mean) ? r.true_mean : r.upper});
    const double x = double(a);
    p.lines({x, x}, {r.lower, r.upper}, "", g::RGBA{37, 99, 235, 0.7}, 2.2);
    p.lines({x - 0.12, x + 0.12}, {r.lower, r.lower}, "", g::RGBA{37, 99, 235, 0.7}, 1.6);
    p.lines({x - 0.12, x + 0.12}, {r.upper, r.upper}, "", g::RGBA{37, 99, 235, 0.7}, 1.6);
    ticks.push_back(x), labels.push_back(r.name);
  }
  const double span = std::max(hi - lo, 1e-9);
  std::vector<double> xs, est, tx, tm;
  for (std::size_t a = 0; a < arms.size(); ++a) {
    xs.push_back(double(a)), est.push_back(arms[a].estimate);
    if (std::isfinite(arms[a].true_mean)) tx.push_back(double(a)), tm.push_back(arms[a].true_mean);
    p.text(double(a), arms[a].upper + 0.05 * span, std::format("{:.0f}", arms[a].pulls), g::RGBA{30, 41, 59}, 10);
  }
  p.points(xs, est, "estimate", g::RGBA{37, 99, 235}, 7);
  if (!tx.empty()) {
    // True means as short horizontal ticks drawn in a contrasting colour.
    for (std::size_t i = 0; i < tx.size(); ++i) p.lines({tx[i] - 0.25, tx[i] + 0.25}, {tm[i], tm[i]}, i == 0 ? "true mean" : "", g::RGBA{220, 38, 38}, 2.4);
  }
  p.x_ticks(ticks, labels).x_label("arm (pulls above each interval)").y_label("mean reward").y_limits(lo - 0.08 * span, hi + 0.15 * span).title(title);
  p.subtitle(std::format("interval: {}; highest upper bound {}, highest estimate {}", bound_label, arms[top_upper].name, arms[top_est].name));
  return p;
}

} // namespace datamunge::rl
