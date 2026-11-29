/// @file extremal_plots.cpp
/// @brief Cluster and extremal-index plots.

#include <datamunge/stats/extremal_plots.hpp>

#include "model_plot_helpers.hpp"

#include <algorithm>
#include <cmath>
#include <format>
#include <set>
#include <stdexcept>

namespace datamunge::stats {

using graphics::RGBA;
using graphics::RPlot;
using namespace plot_detail;

RPlot plot_clusters(const std::vector<double>& data, double threshold, std::size_t run_length, std::size_t first,
                    std::size_t last) {
  const auto d = decluster(data, threshold, run_length);
  last = std::min(last, data.size());
  if (first >= last) throw std::invalid_argument("plot_clusters: empty window");
  auto p = RPlot::create();
  std::vector<double> tx, ty;
  for (std::size_t t = first; t < last; ++t) tx.push_back(static_cast<double>(t)), ty.push_back(data[t]);
  double lo = *std::ranges::min_element(ty), hi = *std::ranges::max_element(ty);
  // Light band over each cluster's span inside the window.
  std::vector<double> span_lo(d.cluster_maxima.size(), kNaN), span_hi(d.cluster_maxima.size(), kNaN);
  for (std::size_t j = 0; j < d.exceedance_index.size(); ++j) {
    const auto c = d.cluster[j];
    const double t = static_cast<double>(d.exceedance_index[j]);
    span_lo[c] = std::isnan(span_lo[c]) ? t : std::min(span_lo[c], t);
    span_hi[c] = std::isnan(span_hi[c]) ? t : std::max(span_hi[c], t);
  }
  for (std::size_t c = 0; c < span_lo.size(); ++c) {
    if (span_hi[c] < static_cast<double>(first) || span_lo[c] >= static_cast<double>(last)) continue;
    const double a = span_lo[c] - 0.5, b = span_hi[c] + 0.5;
    p.polygon({a, b, b, a}, {lo, lo, hi, hi}, c % 2 ? RGBA{220, 38, 38, 0.08} : RGBA{37, 99, 235, 0.08}, true);
  }
  p.lines(tx, ty, kGrey, 1.0).abline_h(threshold, kInk, 1.2);
  std::vector<double> bx, by, rx, ry, mx, my;
  std::size_t n_window = 0;
  std::set<std::size_t> clusters_window;
  for (std::size_t j = 0; j < d.exceedance_index.size(); ++j) {
    const auto t = d.exceedance_index[j];
    if (t < first || t >= last) continue;
    ++n_window, clusters_window.insert(d.cluster[j]);
    (d.cluster[j] % 2 ? rx : bx).push_back(static_cast<double>(t));
    (d.cluster[j] % 2 ? ry : by).push_back(data[t]);
  }
  for (std::size_t c = 0; c < d.cluster_maxima.size(); ++c) {
    const auto t = d.cluster_maximum_index[c];
    if (t >= first && t < last) mx.push_back(static_cast<double>(t)), my.push_back(d.cluster_maxima[c]);
  }
  if (!bx.empty()) p.points(bx, by, "exceedances (alternate clusters)", kBlue, 3.5);
  if (!rx.empty()) p.points(rx, ry, "", kRed, 3.5);
  if (!mx.empty()) p.points(mx, my, "cluster maximum", kInk, 6.5);
  if (!bx.empty()) p.points(bx, by, kBlue, 3.5);
  if (!rx.empty()) p.points(rx, ry, kRed, 3.5);
  p.title("Exceedance clusters")
      .subtitle(std::format("u = {:g}, r = {}: {} exceedances in {} clusters (whole series: {} in {})", threshold,
                            run_length, n_window, clusters_window.size(), d.exceedance_index.size(),
                            d.cluster_maxima.size()))
      .x_label("Time index")
      .y_label("Value")
      .y_limits(lo - 0.03 * (hi - lo), hi + 0.22 * (hi - lo));
  return p;
}

RPlot plot_extremal_index(const std::vector<double>& data, const std::vector<double>& thresholds,
                          const ExtremalIndexOptions& options) {
  if (thresholds.size() < 2) throw std::invalid_argument("plot_extremal_index: need at least two thresholds");
  std::vector<double> u, th, lo, hi;
  for (double t : thresholds) {
    const auto e = extremal_index(data, t, options);
    u.push_back(t), th.push_back(e.theta);
    lo.push_back(std::isfinite(e.lower) ? e.lower : e.theta), hi.push_back(std::isfinite(e.upper) ? e.upper : e.theta);
  }
  auto p = RPlot::create();
  p.abline_h(1, kLight, 1.0);
  if (options.bootstrap > 0) p.ribbon(u, lo, hi, RGBA{37, 99, 235, 0.18});
  p.lines(u, th, kBlue, 2.2).points(u, th, kBlue, 4);
  const double ymin = std::max(0.0, *std::ranges::min_element(lo) - 0.1);
  p.title("Extremal index against threshold")
      .subtitle(std::format("{} estimator{}; 1 = no clustering",
                            options.method == ExtremalIndexMethod::intervals ? "intervals"
                                                                             : std::format("runs (r = {})", options.run_length),
                            options.bootstrap > 0 ? std::format(", {:g}% cluster bootstrap", 100 * options.confidence) : ""))
      .x_label("Threshold u")
      .y_label("θ")
      .y_limits(ymin, 1.1);
  return p;
}

} // namespace datamunge::stats
