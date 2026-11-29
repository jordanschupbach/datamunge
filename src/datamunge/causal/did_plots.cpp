/// @file did_plots.cpp
/// @brief Event-study and group-trend figures.

#include <datamunge/causal/did_plots.hpp>

#include "../stats/model_plot_helpers.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <format>
#include <map>
#include <set>
#include <stdexcept>

namespace datamunge::causal {

using graphics::RGBA;
using graphics::RPlot;
using namespace stats::plot_detail;

/// @brief Helpers private to this file.
namespace {

/// @brief Copy of a colour at alpha 0.35, for bands.
RGBA with_alpha_light(RGBA c) {
  c.alpha = 0.35;
  return c;
}

} // namespace

RPlot plot_event_study(const StaggeredDid& result, const std::vector<double>& truth) {
  const auto& es = result.event_study;
  if (es.empty()) throw std::invalid_argument("plot_event_study: empty event study");
  if (!truth.empty() && truth.size() != es.size()) throw std::invalid_argument("plot_event_study: one true value per event time");
  std::vector<double> px, py, pl, pu, qx, qy, ql, qu;
  std::size_t pre = 0, excl = 0;
  for (const auto& e : es) {
    const bool post = e.key >= 0;
    (post ? qx : px).push_back(e.key), (post ? qy : py).push_back(e.att);
    (post ? ql : pl).push_back(std::isfinite(e.lower) ? e.lower : e.att);
    (post ? qu : pu).push_back(std::isfinite(e.upper) ? e.upper : e.att);
    if (!post && std::isfinite(e.standard_error)) {
      ++pre;
      excl += e.lower > 0 || e.upper < 0;
    }
  }
  auto p = RPlot::create();
  p.abline_h(0, kInk, 1.0).abline_v(-0.5, kLight, 1.0);
  if (!px.empty()) p.segments(px, pl, px, pu, kGrey, 2.0).points(px, py, "pre-adoption", kGrey, 5);
  if (!qx.empty()) p.segments(qx, ql, qx, qu, kBlue, 2.0).points(qx, qy, "post-adoption", kBlue, 5);
  if (!truth.empty()) {
    std::vector<double> tx;
    for (const auto& e : es) tx.push_back(e.key);
    p.lines(tx, truth, "true effect", kRed, 1.8);
  }
  double lo = 0, hi = 0;
  for (const auto& v : {pl, ql})
    for (double x : v) lo = std::min(lo, x);
  for (const auto& v : {pu, qu})
    for (double x : v) hi = std::max(hi, x);
  for (double t : truth) lo = std::min(lo, t), hi = std::max(hi, t);
  const auto& d = result.dynamic_overall;
  p.title("Event study")
      .subtitle(std::format("pre-adoption: {} of {} intervals exclude 0; mean post effect {:.3g} [{:.3g}, {:.3g}]", excl, pre,
                            d.att, d.lower, d.upper))
      .x_label("Periods since adoption")
      .y_label("Effect")
      .y_limits(lo - 0.08 * (hi - lo), hi + 0.25 * (hi - lo));
  return p;
}

RPlot plot_did_trends(const std::vector<double>& unit, const std::vector<double>& period, const std::vector<double>& cohort,
                      const std::vector<double>& outcome) {
  const std::size_t n = unit.size();
  if (period.size() != n || cohort.size() != n || outcome.size() != n)
    throw std::invalid_argument("plot_did_trends: all columns must have the same length");
  std::map<double, std::map<double, std::pair<double, double>>> sums;  // cohort -> period -> (sum, count)
  for (std::size_t i = 0; i < n; ++i) {
    auto& s = sums[cohort[i]][period[i]];
    s.first += outcome[i], s.second += 1;
  }
  if (!sums.contains(0.0)) throw std::invalid_argument("plot_did_trends: need never-treated units (cohort 0)");
  const auto mean_at = [&](double g, double t) {
    const auto& m = sums[g];
    const auto it = m.find(t);
    return it == m.end() ? kNaN : it->second.first / it->second.second;
  };
  const std::array<RGBA, 6> palette{RGBA{37, 99, 235}, RGBA{220, 38, 38}, RGBA{22, 163, 74}, RGBA{217, 119, 6},
                                    RGBA{124, 58, 237}, RGBA{8, 145, 178}};
  auto p = RPlot::create();
  std::size_t k = 0;
  double lo = 1e300, hi = -1e300;
  for (const auto& [g, by_t] : sums) {
    std::vector<double> x, y;
    for (const auto& [t, s] : by_t) x.push_back(t), y.push_back(s.first / s.second);
    for (double v : y) lo = std::min(lo, v), hi = std::max(hi, v);
    const RGBA c = g == 0 ? kInk : palette[k++ % palette.size()];
    p.lines(x, y, g == 0 ? "never treated" : std::format("adopt in {:g}", g), c, 2.0).points(x, y, c, 3.5);
    if (g == 0) continue;
    p.abline_v(g - 0.5, with_alpha_light(c), 1.0);
    // Counterfactual: mean at g - 1 plus the never-treated change since g - 1.
    const double base = mean_at(g, g - 1), cbase = mean_at(0, g - 1);
    if (!std::isfinite(base) || !std::isfinite(cbase)) continue;
    std::vector<double> cx{g - 1}, cy{base};
    for (const auto& [t, s] : by_t)
      if (t >= g) {
        const double ct = mean_at(0, t);
        if (std::isfinite(ct)) cx.push_back(t), cy.push_back(base + ct - cbase);
      }
    for (double v : cy) lo = std::min(lo, v), hi = std::max(hi, v);
    if (cx.size() >= 2) {
      // Dashes drawn as short segments.
      std::vector<double> x0, y0, x1, y1;
      for (std::size_t j = 0; j + 1 < cx.size(); ++j)
        for (int s = 0; s < 4; ++s) {
          const double a = s / 4.0, b = a + 0.14;
          x0.push_back(cx[j] + a * (cx[j + 1] - cx[j])), y0.push_back(cy[j] + a * (cy[j + 1] - cy[j]));
          x1.push_back(cx[j] + b * (cx[j + 1] - cx[j])), y1.push_back(cy[j] + b * (cy[j + 1] - cy[j]));
        }
      p.segments(x0, y0, x1, y1, c, 2.0);
    }
  }
  p.title("Group means over time")
      .subtitle("dashed: counterfactual under parallel trends with never-treated units")
      .x_label("Period")
      .y_label("Mean outcome")
      .y_limits(lo - 0.05 * (hi - lo), hi + 0.5 * (hi - lo));
  return p;
}

} // namespace datamunge::causal
