/// @file tail_index_plots.cpp
/// @brief Tail-index paths with bands.

#include <datamunge/stats/tail_index_plots.hpp>

#include "model_plot_helpers.hpp"

#include <algorithm>
#include <cmath>
#include <format>
#include <stdexcept>

namespace datamunge::stats {

using graphics::RGBA;
using graphics::RPlot;
using namespace plot_detail;

RPlot plot_tail_index(const std::vector<double>& data, std::size_t k_min, std::size_t k_max,
                      const std::vector<TailIndexMethod>& methods, double confidence, double reference) {
  if (methods.empty()) throw std::invalid_argument("plot_tail_index: need at least one method");
  struct Path {
    TailIndexMethod method;
    std::vector<double> k, e, l, u;
  };
  std::vector<Path> paths;
  double lo = 1e300, hi = -1e300;
  for (const auto m : methods) {
    std::size_t top = k_max;
    if (m == TailIndexMethod::pickands) top = std::min(k_max, data.size() / 4);
    if (top < k_min) continue;
    Path path{m, {}, {}, {}, {}};
    for (const auto& r : tail_index_path(data, m, k_min, top, confidence))
      if (std::isfinite(r.estimate)) {
        path.k.push_back(static_cast<double>(r.k)), path.e.push_back(r.estimate);
        path.l.push_back(std::isfinite(r.lower) ? r.lower : r.estimate);
        path.u.push_back(std::isfinite(r.upper) ? r.upper : r.estimate);
      }
    if (path.k.size() < 2) continue;
    // Pickands bands are very wide; only its estimates set the axis.
    const bool pick = m == TailIndexMethod::pickands;
    for (std::size_t i = 0; i < path.k.size(); ++i)
      lo = std::min(lo, pick ? path.e[i] : path.l[i]), hi = std::max(hi, pick ? path.e[i] : path.u[i]);
    paths.push_back(std::move(path));
  }
  if (!(hi > lo)) throw std::invalid_argument("plot_tail_index: no estimates in the k range");
  if (std::isfinite(reference)) lo = std::min(lo, reference), hi = std::max(hi, reference);
  const double ylo = lo - 0.1 * (hi - lo), yhi = hi + 0.3 * (hi - lo);
  auto p = RPlot::create();
  for (auto& path : paths) {
    const auto m = path.method;
    for (auto& v : path.l) v = std::clamp(v, ylo, yhi);
    for (auto& v : path.u) v = std::clamp(v, ylo, yhi);
    const RGBA c = m == TailIndexMethod::hill ? kBlue : m == TailIndexMethod::moment ? kRed : kGrey;
    const char* name = m == TailIndexMethod::hill ? "Hill" : m == TailIndexMethod::moment ? "moment" : "Pickands";
    RGBA band = c;
    band.alpha = m == TailIndexMethod::pickands ? 0.10 : 0.16;
    p.ribbon(path.k, path.l, path.u, band).lines(path.k, path.e, name, c, m == TailIndexMethod::hill ? 2.4 : 1.8);
  }
  if (std::isfinite(reference)) {
    std::vector<double> x0, x1, y;
    const double step = (static_cast<double>(k_max) - static_cast<double>(k_min)) / 40.0;
    for (double x = static_cast<double>(k_min); x < static_cast<double>(k_max); x += 2 * step)
      x0.push_back(x), x1.push_back(std::min(x + step, static_cast<double>(k_max))), y.push_back(reference);
    p.segments(x0, y, x1, y, kInk, 1.4);
  }
  p.title("Extreme value index against k")
      .subtitle(std::format("{} observations; {:g}% pointwise bands (ignore bias){}", data.size(), 100 * confidence,
                            std::isfinite(reference) ? std::format("; dashed: ξ = {:.3g}", reference) : ""))
      .x_label("k (number of upper order statistics)")
      .y_label("Estimated ξ")
      .x_limits(static_cast<double>(k_min), static_cast<double>(k_max))
      .y_limits(ylo, yhi);
  return p;
}

} // namespace datamunge::stats
