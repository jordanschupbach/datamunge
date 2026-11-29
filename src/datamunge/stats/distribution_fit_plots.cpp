/// @file distribution_fit_plots.cpp
/// @brief Density, QQ, PP and CDF goodness-of-fit panels.

#include <datamunge/stats/distribution_fit_plots.hpp>

#include "model_plot_helpers.hpp"

#include <algorithm>
#include <cmath>
#include <format>
#include <stdexcept>

namespace datamunge::stats {

using graphics::RGBA;
using graphics::RLayout;
using graphics::RPlot;
using namespace plot_detail;

RLayout plot_distribution_fit(const std::vector<double>& data, const ContinuousLaw& law, const std::string& name,
                              std::size_t bins) {
  if (data.size() < 5) throw std::invalid_argument("plot_distribution_fit: need at least 5 observations");
  if (!law.pdf || !law.cdf || !law.quantile) throw std::invalid_argument("plot_distribution_fit: law needs pdf, cdf and quantile");
  std::vector<double> x = data;
  for (double v : x)
    if (!std::isfinite(v)) throw std::invalid_argument("plot_distribution_fit: observations must be finite");
  std::ranges::sort(x);
  const std::size_t n = x.size();
  const double nd = static_cast<double>(n);
  if (bins == 0) bins = static_cast<std::size_t>(std::ceil(std::log2(nd))) + 1;
  const double lo = x.front(), hi = x.back(), width = (hi - lo) / static_cast<double>(bins);
  // Histogram.
  auto hist = RPlot::create();
  std::vector<double> count(bins, 0.0);
  for (double v : x) count[std::min(bins - 1, static_cast<std::size_t>((v - lo) / width))] += 1;
  double top = 0;
  for (std::size_t b = 0; b < bins; ++b) {
    const double a = lo + width * static_cast<double>(b), e = a + width, h = count[b] / (nd * width);
    if (h > 0) hist.polygon({a, e, e, a}, {0, 0, h, h}, RGBA{191, 219, 254}, true);
    top = std::max(top, h);
  }
  const double pad = 0.1 * (hi - lo);
  std::vector<double> gx, gy;
  for (double g : linspace(lo - pad, hi + pad, 300)) {
    const double d = law.pdf(g);
    gx.push_back(g), gy.push_back(std::isfinite(d) ? d : 0.0);
    if (std::isfinite(d)) top = std::max(top, d);
  }
  hist.lines(gx, gy, kBlue, 2.2);
  hist.title("Density").subtitle(std::format("{} over a histogram of {} observations", name, n)).x_label("x").y_label("Density").y_limits(0, top * 1.15);
  // QQ and PP.
  std::vector<double> q(n), p(n), u(n), fx(n);
  double ks = 0;
  for (std::size_t i = 0; i < n; ++i) {
    p[i] = (static_cast<double>(i) + 0.5) / nd;
    q[i] = law.quantile(p[i]);
    fx[i] = law.cdf(x[i]);
    ks = std::max({ks, std::abs(static_cast<double>(i + 1) / nd - fx[i]), std::abs(fx[i] - static_cast<double>(i) / nd)});
  }
  auto qq = RPlot::create();
  const double a = std::min(q.front(), x.front()), b = std::max(q.back(), x.back());
  qq.lines({a, b}, {a, b}, kGrey, 1.2).points(q, x, RGBA{37, 99, 235, 0.6}, 3.5);
  qq.title("Q-Q plot").subtitle("tails: departures at the ends").x_label(std::format("{} quantile", name)).y_label("Sample quantile");
  auto pp = RPlot::create();
  pp.lines({0, 1}, {0, 1}, kGrey, 1.2).points(p, fx, RGBA{37, 99, 235, 0.6}, 3.5);
  pp.title("P-P plot").subtitle("centre: departures in the middle").x_label("Empirical probability (i - 1/2)/n").y_label("Fitted probability").x_limits(0, 1).y_limits(0, 1);
  // ECDF steps against the fitted CDF.
  auto cdf = RPlot::create();
  std::vector<double> sx{x.front() - pad}, sy{0.0};
  for (std::size_t i = 0; i < n; ++i) {
    sx.push_back(x[i]), sy.push_back(static_cast<double>(i) / nd);
    sx.push_back(x[i]), sy.push_back(static_cast<double>(i + 1) / nd);
  }
  sx.push_back(x.back() + pad), sy.push_back(1.0);
  std::vector<double> cy;
  for (double g : gx) cy.push_back(law.cdf(g));
  cdf.lines(sx, sy, "empirical", kInk, 1.4).lines(gx, cy, name, kBlue, 2.2);
  cdf.title("Distribution functions").subtitle(std::format("Kolmogorov-Smirnov distance {:.3f}", ks)).x_label("x").y_label("Cumulative probability").y_limits(0, 1.25);
  auto layout = RLayout::create(2, 2);
  layout.add(hist).add(qq).add(pp).add(cdf).size(1100, 820).fit_panels();
  return layout;
}

} // namespace datamunge::stats
