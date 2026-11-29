/// @file tolerance_plots.cpp
/// @brief Statistical intervals plot.

#include <datamunge/stats/tolerance_plots.hpp>

#include <datamunge/random/distributions.hpp>

#include "model_plot_helpers.hpp"

#include <algorithm>
#include <cmath>
#include <format>
#include <stdexcept>

namespace datamunge::stats {

using graphics::RGBA;
using graphics::RPlot;
using namespace plot_detail;

RPlot plot_statistical_intervals(const std::vector<double>& x, const IntervalPlotOptions& o) {
  const std::size_t n = x.size();
  if (n < 3) throw std::invalid_argument("plot_statistical_intervals: need at least 3 observations");
  for (double v : x)
    if (!std::isfinite(v)) throw std::invalid_argument("plot_statistical_intervals: observations must be finite");
  const auto tol = normal_tolerance_interval(x, o.coverage, o.confidence);
  const auto np = nonparametric_tolerance_interval(x, o.coverage, o.confidence);
  const double nd = static_cast<double>(n);
  double mean = 0, ss = 0;
  for (double v : x) mean += v / nd;
  for (double v : x) ss += (v - mean) * (v - mean);
  const double sd = std::sqrt(ss / (nd - 1));
  const double t = random::student_t_quantile(0.5 + o.confidence / 2, nd - 1);
  struct Row {
    std::string label;
    double lo, hi;
    RGBA color;
    bool ok;
  };
  const int pct = static_cast<int>(std::lround(100 * o.confidence)), cov = static_cast<int>(std::lround(100 * o.coverage));
  const std::vector<Row> rows{
      {std::format("{}% CI for the mean", pct), mean - t * sd / std::sqrt(nd), mean + t * sd / std::sqrt(nd), kInk, true},
      {std::format("{}% prediction interval", pct), mean - t * sd * std::sqrt(1 + 1 / nd), mean + t * sd * std::sqrt(1 + 1 / nd), kBlue, true},
      {std::format("{}%/{}% normal tolerance", cov, pct), tol.lower, tol.upper, RGBA{22, 163, 74}, true},
      {std::format("{}%/{}% distribution-free", cov, pct), np.lower, np.upper, RGBA{217, 119, 6}, np.feasible && std::isfinite(np.lower) && std::isfinite(np.upper)},
  };
  double lo = *std::ranges::min_element(x), hi = *std::ranges::max_element(x);
  for (const auto& r : rows)
    if (r.ok) lo = std::min(lo, r.lo), hi = std::max(hi, r.hi);
  for (double v : {o.true_lower, o.true_upper, o.true_mean})
    if (std::isfinite(v)) lo = std::min(lo, v), hi = std::max(hi, v);
  const double span = hi - lo, pad = 0.12 * span;
  // Decimals so that the limits show about three significant digits of the plotted range.
  const int digits = span > 0 ? std::clamp(2 - static_cast<int>(std::floor(std::log10(span))), 0, 6) : 2;
  auto p = RPlot::create();
  // Sample strip at y = 5 with a deterministic jitter.
  std::vector<double> sy;
  for (std::size_t i = 0; i < n; ++i) sy.push_back(5.0 + 0.32 * (std::fmod(0.618034 * static_cast<double>(i), 1.0) - 0.5));
  p.points(x, sy, RGBA{100, 116, 139, 0.65}, 3.5);
  std::vector<double> ty{5.0};
  std::vector<std::string> tl{std::format("sample (n = {})", n)};
  for (std::size_t k = 0; k < rows.size(); ++k) {
    const auto& r = rows[k];
    const double y = 4.0 - static_cast<double>(k);
    ty.push_back(y), tl.push_back(r.label);
    if (!r.ok) {
      p.text(mean, y, "needs more data", kGrey, 11);
      continue;
    }
    p.segments({r.lo}, {y}, {r.hi}, {y}, r.color, 4.0).segments({r.lo, r.hi}, {y - 0.15, y - 0.15}, {r.lo, r.hi}, {y + 0.15, y + 0.15}, r.color, 2.0);
    p.text(r.lo, y + 0.3, std::format("{:.{}f}", r.lo, digits), r.color, 10).text(r.hi, y + 0.3, std::format("{:.{}f}", r.hi, digits), r.color, 10);
  }
  p.points({mean}, {5.0}, kInk, 7);
  std::string sub = std::format("mean {:.4g}, SD {:.3g}", mean, sd);
  if (std::isfinite(o.true_mean)) {
    p.abline_v(o.true_mean, RGBA{220, 38, 38, 0.6}, 1.2);
    sub += "; red: true mean";
  }
  if (std::isfinite(o.true_lower) && std::isfinite(o.true_upper)) {
    p.abline_v(o.true_lower, RGBA{22, 163, 74, 0.6}, 1.2).abline_v(o.true_upper, RGBA{22, 163, 74, 0.6}, 1.2);
    sub += std::format("; green: true central {}%", cov);
  }
  p.y_ticks(ty, tl);
  p.title("Confidence, prediction and tolerance intervals").subtitle(sub).x_label(o.x_label).y_label("")
      .x_limits(lo - pad, hi + pad).y_limits(0.4, 5.5);
  return p;
}

} // namespace datamunge::stats
