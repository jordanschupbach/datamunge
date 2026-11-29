/// @file multiple_comparison_plots.cpp
/// @brief Simultaneous-interval plots for multiple comparisons.

#include <datamunge/stats/multiple_comparison_plots.hpp>

#include <datamunge/random/distributions.hpp>

#include "model_plot_helpers.hpp"

#include <algorithm>
#include <cmath>
#include <format>
#include <map>
#include <numeric>
#include <stdexcept>

namespace datamunge::stats {

using graphics::RGBA;
using graphics::RPlot;
using namespace plot_detail;

namespace {

std::string name_of(const std::vector<std::string>& names, std::size_t i, const char* who) {
  if (names.empty()) return std::to_string(i + 1);
  if (i >= names.size()) throw std::invalid_argument(std::format("{}: too few names", who));
  return names[i];
}

} // namespace

RPlot plot_simultaneous_intervals(const std::vector<SimultaneousInterval>& intervals, double confidence,
                                  const std::string& title, const std::string& x_label) {
  if (intervals.empty()) throw std::invalid_argument("plot_simultaneous_intervals: no intervals");
  if (!(confidence > 0 && confidence < 1)) throw std::invalid_argument("plot_simultaneous_intervals: confidence must lie in (0, 1)");
  double lo = 0, hi = 0;
  for (const auto& c : intervals) {
    if (std::isnan(c.estimate)) throw std::invalid_argument("plot_simultaneous_intervals: NaN estimate");
    lo = std::min(lo, c.estimate), hi = std::max(hi, c.estimate);
    if (std::isfinite(c.lower)) lo = std::min(lo, c.lower);
    if (std::isfinite(c.upper)) hi = std::max(hi, c.upper);
  }
  const double pad = 0.08 * (hi - lo > 0 ? hi - lo : 1.0), xlo = lo - pad, xhi = hi + pad;
  const std::size_t n = intervals.size();
  auto p = RPlot::create();
  p.abline_v(0, kInk, 1.2);
  std::vector<std::string> labels(n);
  std::size_t excluded = 0, longest = 0;
  const double alpha = 1 - confidence;
  std::vector<double> sx, sy, gx, gy;
  for (std::size_t k = 0; k < n; ++k) {
    const auto& c = intervals[k];
    const double y = static_cast<double>(n - 1 - k);
    const bool sig = c.p_adjusted < alpha;
    excluded += sig;
    const RGBA col = sig ? kRed : kGrey;
    const double a = std::isfinite(c.lower) ? c.lower : xlo, b = std::isfinite(c.upper) ? c.upper : xhi;
    p.segments({a}, {y}, {b}, {y}, col, 2.5);
    if (std::isfinite(c.lower)) p.segments({a}, {y - 0.12}, {a}, {y + 0.12}, col, 2.5);
    if (std::isfinite(c.upper)) p.segments({b}, {y - 0.12}, {b}, {y + 0.12}, col, 2.5);
    (sig ? sx : gx).push_back(c.estimate), (sig ? sy : gy).push_back(y);
    labels[n - 1 - k] = c.label;
    longest = std::max(longest, c.label.size());
  }
  if (!sx.empty()) p.points(sx, sy, kRed, 5);
  if (!gx.empty()) p.points(gx, gy, kGrey, 5);
  p.y_tick_labels(labels)
      .margins(std::max(90.0, 7.0 * static_cast<double>(longest) + 30.0), 24, 72, 72)
      .title(title)
      .subtitle(std::format("red: {} of {} exclude 0 ({:g}% family-wise)", excluded, n, 100 * confidence))
      .x_label(x_label)
      .y_label("")
      .x_limits(xlo, xhi)
      .y_limits(-0.6, static_cast<double>(n) - 0.4 + 0.5);
  return p;
}

RPlot plot_dunnett(const DunnettResult& result, const std::vector<std::string>& names, std::size_t control,
                   double confidence) {
  std::vector<SimultaneousInterval> iv;
  for (const auto& c : result.comparisons)
    iv.push_back({std::format("{} - {}", name_of(names, c.treatment, "plot_dunnett"), name_of(names, control, "plot_dunnett")),
                  c.estimate, c.conf_low, c.conf_high, c.p_value});
  return plot_simultaneous_intervals(iv, confidence, "Dunnett comparisons with control", "Difference in means");
}

RPlot plot_games_howell(const std::vector<GamesHowellComparison>& comparisons, const std::vector<std::string>& names,
                        double confidence) {
  std::vector<SimultaneousInterval> iv;
  for (const auto& c : comparisons)
    iv.push_back({std::format("{} - {}", name_of(names, c.group1, "plot_games_howell"), name_of(names, c.group2, "plot_games_howell")),
                  c.difference, c.lower, c.upper, c.p_adjusted});
  return plot_simultaneous_intervals(iv, confidence, "Games-Howell comparisons", "Difference in means");
}

RPlot plot_dunn(const std::vector<double>& values, const std::vector<std::size_t>& group_sizes,
                const std::vector<std::string>& names, double confidence, PAdjustMethod adjustment) {
  if (!(confidence > 0 && confidence < 1)) throw std::invalid_argument("plot_dunn: confidence must lie in (0, 1)");
  const auto tests = dunn_test(values, group_sizes, adjustment);
  // Tie correction of the pooled rank variance.
  const double n = static_cast<double>(values.size());
  std::map<double, double> ties;
  for (double v : values) ties[v] += 1;
  double t = 0;
  for (const auto& [v, c] : ties) t += c * c * c - c;
  const double s2 = n * (n + 1) / 12 - t / (12 * (n - 1));
  const double m = static_cast<double>(tests.size());
  const double z = random::normal_quantile(1 - (1 - confidence) / (2 * m));
  std::vector<SimultaneousInterval> iv;
  for (const auto& c : tests) {
    const double se = std::sqrt(s2 * (1.0 / static_cast<double>(group_sizes[c.group1]) + 1.0 / static_cast<double>(group_sizes[c.group2])));
    iv.push_back({std::format("{} - {}", name_of(names, c.group1, "plot_dunn"), name_of(names, c.group2, "plot_dunn")),
                  c.rank_difference, c.rank_difference - z * se, c.rank_difference + z * se, c.p_adjusted});
  }
  auto p = plot_simultaneous_intervals(iv, confidence, "Dunn rank comparisons", "Difference in mean ranks");
  p.subtitle(std::format("red: adjusted p < {:g}; {:g}% Bonferroni intervals", 1 - confidence, 100 * confidence));
  return p;
}

} // namespace datamunge::stats
