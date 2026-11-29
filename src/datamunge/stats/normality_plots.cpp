/// @file normality_plots.cpp
/// @brief Normal QQ envelope and normality display.

#include <datamunge/stats/normality_plots.hpp>

#include <datamunge/random/distributions.hpp>
#include <datamunge/random/random.hpp>
#include <datamunge/stats/additional_tests.hpp>
#include <datamunge/stats/edf_tests.hpp>

#include "model_plot_helpers.hpp"

#include <algorithm>
#include <cmath>
#include <format>
#include <random>
#include <stdexcept>

namespace datamunge::stats {

using graphics::RGBA;
using graphics::RPlot;
using namespace plot_detail;

namespace {

std::vector<double> standardized_sorted(std::vector<double> x) {
  const double n = static_cast<double>(x.size());
  double m = 0, v = 0;
  for (double a : x) m += a / n;
  for (double a : x) v += (a - m) * (a - m) / (n - 1);
  const double s = std::sqrt(v);
  for (double& a : x) a = (a - m) / s;
  std::ranges::sort(x);
  return x;
}

} // namespace

NormalQqEnvelope normal_qq_envelope(const std::vector<double>& sample, double confidence, std::size_t simulations,
                                    std::uint64_t seed) {
  if (sample.size() < 3) throw std::invalid_argument("normal_qq_envelope: need at least 3 observations");
  for (double v : sample)
    if (!std::isfinite(v)) throw std::invalid_argument("normal_qq_envelope: observations must be finite");
  if (std::ranges::all_of(sample, [&](double v) { return v == sample[0]; }))
    throw std::invalid_argument("normal_qq_envelope: observations must not all be equal");
  if (!(confidence > 0 && confidence < 1)) throw std::invalid_argument("normal_qq_envelope: confidence must lie in (0, 1)");
  if (simulations < 99) throw std::invalid_argument("normal_qq_envelope: need at least 99 simulations");
  const std::size_t n = sample.size(), b = simulations;
  NormalQqEnvelope out;
  out.sample = standardized_sorted(sample);
  for (std::size_t i = 0; i < n; ++i)
    out.theoretical.push_back(random::normal_quantile((static_cast<double>(i) + 0.625) / (static_cast<double>(n) + 0.25)));
  std::mt19937_64 rng(seed);
  std::normal_distribution<double> z;
  const auto simulate = [&] {
    std::vector<double> v(n);
    for (double& a : v) a = z(rng);
    return standardized_sorted(std::move(v));
  };
  // The envelope comes from one set of samples; its depth is calibrated on a second, independent
  // set, so that the coverage holds for a new sample rather than for the samples that built it.
  std::vector<std::vector<double>> column(n, std::vector<double>(b));
  for (std::size_t j = 0; j < b; ++j) {
    const auto s = simulate();
    for (std::size_t i = 0; i < n; ++i) column[i][j] = s[i];
  }
  for (auto& c : column) std::ranges::sort(c);
  // Depth of a sample: the smallest, over order statistics, of the number of envelope values at
  // or below it and at or above it. It lies inside the depth-k envelope iff its depth is >= k.
  std::vector<std::size_t> depth(b);
  for (std::size_t j = 0; j < b; ++j) {
    const auto s = simulate();
    std::size_t d = b;
    for (std::size_t i = 0; i < n; ++i) {
      const auto below = static_cast<std::size_t>(std::ranges::upper_bound(column[i], s[i]) - column[i].begin());
      const auto above = b - static_cast<std::size_t>(std::ranges::lower_bound(column[i], s[i]) - column[i].begin());
      d = std::min({d, below, above});
    }
    depth[j] = d;
  }
  std::ranges::sort(depth);
  // Largest k with #{depth < k} <= miss: the (miss + 1)-th smallest depth.
  const auto miss = static_cast<std::size_t>(std::floor((1 - confidence) * static_cast<double>(b)));
  const std::size_t k = std::max<std::size_t>(1, depth[std::min(miss, b - 1)]);
  out.pointwise_level = 1 - 2.0 * static_cast<double>(k - 1) / static_cast<double>(b);
  out.coverage = static_cast<double>(std::ranges::count_if(depth, [&](std::size_t d) { return d >= k; })) / static_cast<double>(b);
  for (std::size_t i = 0; i < n; ++i) {
    out.lower.push_back(column[i][k - 1]), out.upper.push_back(column[i][b - k]);
    out.outside += out.sample[i] < out.lower[i] || out.sample[i] > out.upper[i];
  }
  return out;
}

RPlot plot_normality(const std::vector<double>& sample, double confidence, std::size_t simulations, std::uint64_t seed) {
  const auto e = normal_qq_envelope(sample, confidence, simulations, seed);
  auto p = RPlot::create();
  p.ribbon(e.theoretical, e.lower, e.upper, RGBA{37, 99, 235, 0.16});
  const double a = e.theoretical.front(), b = e.theoretical.back();
  p.lines({a, b}, {a, b}, kGrey, 1.2);
  std::vector<double> ix, iy, ox, oy;
  for (std::size_t i = 0; i < e.sample.size(); ++i) {
    const bool out = e.sample[i] < e.lower[i] || e.sample[i] > e.upper[i];
    (out ? ox : ix).push_back(e.theoretical[i]), (out ? oy : iy).push_back(e.sample[i]);
  }
  if (!ix.empty()) p.points(ix, iy, "inside envelope", RGBA{37, 99, 235, 0.8}, 3.5);
  if (!ox.empty()) p.points(ox, oy, "outside envelope", kRed, 4.5);
  std::string tests;
  if (sample.size() <= 5000) {
    const auto sw = shapiro_wilk_test(sample);
    tests = std::format("Shapiro-Wilk W = {:.3f} (p = {:.3g})", sw.statistic, sw.p_value);
  }
  random::SplitMix64 rng(seed);
  const auto ad = anderson_darling_normal_test(sample, simulations, rng);
  tests += std::format("{}A-D A² = {:.3f} (p = {:.3g})", tests.empty() ? "" : "; ", ad.statistic, ad.p_value);
  double lo = std::min(a, e.sample.front()), hi = std::max(b, e.sample.back());
  for (std::size_t i = 0; i < e.lower.size(); ++i) lo = std::min(lo, e.lower[i]), hi = std::max(hi, e.upper[i]);
  p.text(a + 0.68 * (b - a), lo + 0.04 * (hi - lo),
         std::format("{} of {} outside the {:g}% simultaneous envelope{}", e.outside, e.sample.size(), 100 * confidence,
                     e.coverage < confidence - 0.005 ? std::format(" (attained {:.1f}%)", 100 * e.coverage) : ""),
         e.outside ? kRed : kInk, 12);
  p.title("Normal Q-Q plot").subtitle(tests).x_label("Standard normal quantile").y_label("Standardized sample");
  p.y_limits(lo - 0.06 * (hi - lo), hi + 0.2 * (hi - lo));
  return p;
}

} // namespace datamunge::stats
