/// @file sprt_plots.cpp
/// @brief SPRT path plot.

#include <datamunge/stats/sprt_plots.hpp>

#include <datamunge/stats/sequential.hpp>

#include "model_plot_helpers.hpp"

#include <algorithm>
#include <cmath>
#include <format>
#include <stdexcept>

namespace datamunge::stats {

using graphics::RGBA;
using graphics::RPlot;
using namespace plot_detail;

RPlot plot_sprt(double alpha, double beta, const std::vector<std::vector<double>>& increments) {
  const SequentialProbabilityRatioTest design(alpha, beta);
  if (increments.empty()) throw std::invalid_argument("plot_sprt: need at least one path");
  const double a = design.lower_boundary(), b = design.upper_boundary();
  std::size_t longest = 1, up = 0, down = 0, undecided = 0;
  double n_up = 0, n_down = 0, lo = a, hi = b;
  struct Path {
    std::vector<double> x, y;
    SequentialDecision decision;
  };
  std::vector<Path> paths;
  for (const auto& inc : increments) {
    SequentialProbabilityRatioTest test(alpha, beta);
    Path p{{0}, {0}, SequentialDecision::Continue};
    for (std::size_t i = 0; i < inc.size(); ++i) {
      if (std::isnan(inc[i])) throw std::invalid_argument("plot_sprt: NaN increment");
      p.decision = test.observe(inc[i]);
      p.x.push_back(static_cast<double>(i + 1)), p.y.push_back(test.log_likelihood_ratio());
      lo = std::min(lo, p.y.back()), hi = std::max(hi, p.y.back());
      if (p.decision != SequentialDecision::Continue) break;
    }
    longest = std::max(longest, p.x.size() - 1);
    const double n = p.x.back();
    if (p.decision == SequentialDecision::AcceptAlternative) ++up, n_up += n;
    else if (p.decision == SequentialDecision::AcceptNull) ++down, n_down += n;
    else ++undecided;
    paths.push_back(std::move(p));
  }
  const double xmax = static_cast<double>(longest);
  auto plot = RPlot::create();
  plot.polygon({0, xmax, xmax, 0}, {b, b, hi + 0.15 * (hi - lo), hi + 0.15 * (hi - lo)}, RGBA{220, 38, 38, 0.08}, true)
      .polygon({0, xmax, xmax, 0}, {lo - 0.1 * (hi - lo), lo - 0.1 * (hi - lo), a, a}, RGBA{37, 99, 235, 0.08}, true);
  plot.abline_h(0, kLight, 1.0);
  plot.lines({0, xmax}, {b, b}, std::format("accept H1: log LR ≥ {:.3g}", b), kRed, 1.8)
      .lines({0, xmax}, {a, a}, std::format("accept H0: log LR ≤ {:.3g}", a), kBlue, 1.8);
  for (std::size_t k = paths.size(); k-- > 1;) plot.lines(paths[k].x, paths[k].y, RGBA{148, 163, 184, 0.45}, 1.0);
  std::vector<double> rx, ry, bx, by;
  for (const auto& p : paths) {
    if (p.decision == SequentialDecision::AcceptAlternative) rx.push_back(p.x.back()), ry.push_back(p.y.back());
    if (p.decision == SequentialDecision::AcceptNull) bx.push_back(p.x.back()), by.push_back(p.y.back());
  }
  plot.lines(paths[0].x, paths[0].y, kInk, 2.2);
  if (!rx.empty()) plot.points(rx, ry, kRed, paths.size() > 1 ? 2.5 : 5.0);
  if (!bx.empty()) plot.points(bx, by, kBlue, paths.size() > 1 ? 2.5 : 5.0);
  if (paths.size() > 1 && paths[0].decision != SequentialDecision::Continue)
    plot.points({paths[0].x.back()}, {paths[0].y.back()}, kInk, 5.5);
  const auto mean = [](double s, std::size_t c) { return c ? std::format(" (mean {:.3g} observations)", s / static_cast<double>(c)) : std::string{}; };
  plot.title("Sequential probability ratio test")
      .subtitle(std::format("{} of {} accept H1{}, {} accept H0{}, {} undecided", up, paths.size(), mean(n_up, up), down,
                            mean(n_down, down), undecided))
      .x_label("Observations")
      .y_label("Cumulative log likelihood ratio")
      .x_limits(0, xmax)
      .y_limits(lo - 0.1 * (hi - lo), hi + 0.15 * (hi - lo));
  return plot;
}

} // namespace datamunge::stats
