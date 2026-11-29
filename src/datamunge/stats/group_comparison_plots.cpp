/// @file group_comparison_plots.cpp
/// @brief Pairwise group tests and the group comparison plot.

#include <datamunge/stats/group_comparison_plots.hpp>

#include <datamunge/stats/t_test.hpp>
#include <datamunge/stats/wilcoxon_test.hpp>

#include "model_plot_helpers.hpp"

#include <algorithm>
#include <cmath>
#include <format>
#include <numbers>
#include <random>
#include <stdexcept>

namespace datamunge::stats {

using graphics::RGBA;
using graphics::RPlot;
using namespace plot_detail;

namespace {

double quantile7(const std::vector<double>& sorted, double p) {
  const double h = (static_cast<double>(sorted.size()) - 1) * p;
  const auto lo = static_cast<std::size_t>(std::floor(h));
  const auto hi = std::min(lo + 1, sorted.size() - 1);
  return sorted[lo] + (h - static_cast<double>(lo)) * (sorted[hi] - sorted[lo]);
}

double median(std::vector<double> v) {
  std::ranges::sort(v);
  return quantile7(v, 0.5);
}

std::string pformat(double p) {
  if (p < 0.001) return "p < 0.001";
  return std::format("p = {:.3f}", p);
}

const char* adjust_name(PAdjustMethod m) {
  switch (m) {
    case PAdjustMethod::Bonferroni: return "Bonferroni";
    case PAdjustMethod::Holm: return "Holm";
    case PAdjustMethod::Hochberg: return "Hochberg";
    case PAdjustMethod::Hommel: return "Hommel";
    case PAdjustMethod::BH: return "Benjamini-Hochberg";
    case PAdjustMethod::BY: return "Benjamini-Yekutieli";
    case PAdjustMethod::None: return "unadjusted";
  }
  return "";
}

} // namespace

std::vector<GroupPairTest> pairwise_group_tests(const std::vector<std::vector<double>>& groups, PairwiseTest test,
                                                PAdjustMethod adjust) {
  if (groups.size() < 2) throw std::invalid_argument("pairwise_group_tests: need at least two groups");
  std::vector<GroupPairTest> out;
  std::vector<double> p;
  for (std::size_t i = 0; i < groups.size(); ++i)
    for (std::size_t j = i + 1; j < groups.size(); ++j) {
      GroupPairTest r{i, j};
      if (test == PairwiseTest::welch) {
        const auto t = t_test_two_sample(groups[j], groups[i]);
        r.estimate = t.estimate1 - t.estimate2, r.statistic = t.statistic, r.p_value = t.p_value;
      } else {
        const auto w = wilcoxon_rank_sum_test(groups[j], groups[i]);
        r.estimate = median(groups[j]) - median(groups[i]), r.statistic = w.statistic, r.p_value = w.p_value;
      }
      p.push_back(r.p_value);
      out.push_back(r);
    }
  const auto adj = p_adjust(p, adjust);
  for (std::size_t k = 0; k < out.size(); ++k) out[k].p_adjusted = adj[k];
  return out;
}

RPlot plot_group_comparison(const std::vector<std::vector<double>>& groups, const std::vector<std::string>& names,
                            PairwiseTest test, PAdjustMethod adjust, GroupPlotStyle style, double alpha,
                            bool significant_only, std::uint64_t seed) {
  if (!names.empty() && names.size() != groups.size()) throw std::invalid_argument("plot_group_comparison: one name per group");
  if (!(alpha > 0 && alpha < 1)) throw std::invalid_argument("plot_group_comparison: alpha must lie in (0, 1)");
  const auto tests = pairwise_group_tests(groups, test, adjust);
  const std::size_t k = groups.size();
  double lo = 1e300, hi = -1e300;
  for (const auto& g : groups)
    for (double v : g) lo = std::min(lo, v), hi = std::max(hi, v);
  const double range = hi > lo ? hi - lo : 1.0;
  auto p = RPlot::create();
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<double> jitter(-1, 1);
  const bool rain = style == GroupPlotStyle::raincloud;
  for (std::size_t g = 0; g < k; ++g) {
    const double x = static_cast<double>(g + 1);
    std::vector<double> s = groups[g];
    std::ranges::sort(s);
    const double q1 = quantile7(s, 0.25), q2 = quantile7(s, 0.5), q3 = quantile7(s, 0.75), iqr = q3 - q1;
    double wl = s.back(), wh = s.front();
    std::vector<double> out;
    for (double v : s) {
      if (v >= q1 - 1.5 * iqr) wl = std::min(wl, v);
      if (v <= q3 + 1.5 * iqr) wh = std::max(wh, v);
    }
    if (rain) {
      // Half density with Silverman's bandwidth, scaled to a maximum half-width of 0.35.
      const double n = static_cast<double>(s.size());
      double m = 0, var = 0;
      for (double v : s) m += v / n;
      for (double v : s) var += (v - m) * (v - m) / std::max(1.0, n - 1);
      const double h = std::max(1e-12, 0.9 * std::min(std::sqrt(var), iqr / 1.34 > 0 ? iqr / 1.34 : std::sqrt(var)) * std::pow(n, -0.2));
      std::vector<double> gy = linspace(s.front() - 2 * h, s.back() + 2 * h, 120), dens;
      double top = 0;
      for (double y : gy) {
        double d = 0;
        for (double v : s) d += std::exp(-0.5 * (y - v) * (y - v) / (h * h));
        dens.push_back(d), top = std::max(top, d);
      }
      // Trim the tails where the density is below 1% of its peak.
      std::size_t first = 0, last = gy.size() - 1;
      while (first < last && dens[first] < 0.01 * top) ++first;
      while (last > first && dens[last] < 0.01 * top) --last;
      gy = std::vector<double>(gy.begin() + static_cast<std::ptrdiff_t>(first), gy.begin() + static_cast<std::ptrdiff_t>(last) + 1);
      dens = std::vector<double>(dens.begin() + static_cast<std::ptrdiff_t>(first), dens.begin() + static_cast<std::ptrdiff_t>(last) + 1);
      std::vector<double> px, py;
      for (std::size_t i = 0; i < gy.size(); ++i) px.push_back(x + 0.12 + 0.35 * dens[i] / top), py.push_back(gy[i]);
      for (std::size_t i = gy.size(); i-- > 0;) px.push_back(x + 0.12), py.push_back(gy[i]);
      p.polygon(px, py, RGBA{37, 99, 235, 0.35}, true);
      lo = std::min(lo, gy.front()), hi = std::max(hi, gy.back());
      p.box(x, wl, q1, q2, q3, wh, {}, RGBA{147, 197, 253}, 0.12);
    } else {
      p.box(x, wl, q1, q2, q3, wh, {}, RGBA{147, 197, 253}, 0.5);
    }
    std::vector<double> jx, jy;
    for (double v : s) jx.push_back(rain ? x - 0.22 + 0.08 * jitter(rng) : x + 0.12 * jitter(rng)), jy.push_back(v);
    p.points(jx, jy, RGBA{17, 24, 39, 0.55}, 2.5);
  }
  // Brackets: shorter spans first, each on the lowest free level.
  std::vector<const GroupPairTest*> order;
  for (const auto& t : tests)
    if (!significant_only || t.p_adjusted < alpha) order.push_back(&t);
  std::ranges::stable_sort(order, [](const GroupPairTest* a, const GroupPairTest* b) {
    return (a->second - a->first) < (b->second - b->first);
  });
  std::vector<std::vector<std::pair<double, double>>> levels;
  const double step = 0.11 * range, base = hi + 0.06 * range, tick = 0.025 * range;
  double top = hi;
  for (const auto* t : order) {
    const double a = static_cast<double>(t->first + 1), b = static_cast<double>(t->second + 1);
    std::size_t lvl = 0;
    for (;; ++lvl) {
      if (lvl == levels.size()) levels.emplace_back();
      bool clash = false;
      for (const auto& [u, v] : levels[lvl]) clash |= !(b + 0.05 < u || a - 0.05 > v);
      if (!clash) break;
    }
    levels[lvl].emplace_back(a, b);
    const double y = base + step * static_cast<double>(lvl);
    const RGBA c = t->p_adjusted < alpha ? kInk : kGrey;
    p.segments({a + 0.04, a + 0.04, b - 0.04}, {y, y - tick, y - tick}, {b - 0.04, a + 0.04, b - 0.04}, {y, y, y}, c, 1.3);
    p.text((a + b) / 2, y + 0.04 * range, pformat(t->p_adjusted), c, 11);
    top = std::max(top, y + 0.07 * range);
  }
  std::vector<std::string> labels;
  for (std::size_t g = 0; g < k; ++g) labels.push_back(names.empty() ? std::to_string(g + 1) : names[g]);
  std::vector<double> ticks;
  for (std::size_t g = 0; g < k; ++g) ticks.push_back(static_cast<double>(g + 1));
  p.x_ticks(ticks, labels);
  p.title("Group comparison")
      .subtitle(std::format("{}, {}-adjusted p-values", test == PairwiseTest::welch ? "Welch t-tests" : "Wilcoxon rank-sum tests",
                            adjust_name(adjust)))
      .x_label("Group")
      .y_label("Value")
      .x_limits(0.4, static_cast<double>(k) + 0.6)
      .y_limits(lo - 0.05 * range, top + 0.03 * range);
  return p;
}

} // namespace datamunge::stats
