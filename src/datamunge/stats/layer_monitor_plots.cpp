/// @file layer_monitor_plots.cpp
/// @brief Gradient flow, update ratios and per-layer histograms.

#include <datamunge/stats/layer_monitor_plots.hpp>

#include <datamunge/plot/heatmap.hpp>
#include <datamunge/plot/log_axis.hpp>
#include <datamunge/plot/palette.hpp>

#include <algorithm>
#include <cmath>
#include <format>
#include <stdexcept>

namespace datamunge::stats {

namespace {
// Layers coloured along a sequential ramp from input (light) to output (dark).
graphics::RGBA layer_colour(std::size_t i, std::size_t n) {
  const auto scale = graphics::ColorScale::sequential(0.0, 1.0);
  return scale(n > 1 ? 0.15 + 0.8 * static_cast<double>(i) / static_cast<double>(n - 1) : 0.6);
}

graphics::RPlot log_lines(const std::vector<double>& steps, const std::vector<LayerTrace>& layers, const char* who) {
  if (layers.empty()) throw std::invalid_argument(std::string(who) + ": no layers");
  double lo = 1e300, hi = 0;
  for (const auto& l : layers) {
    if (l.values.size() != steps.size() || steps.empty()) throw std::invalid_argument(std::string(who) + ": one value per step");
    for (double v : l.values) {
      if (!(v > 0) || !std::isfinite(v)) throw std::invalid_argument(std::string(who) + ": values must be positive and finite");
      lo = std::min(lo, v), hi = std::max(hi, v);
    }
  }
  auto p = graphics::RPlot::create();
  for (std::size_t q = 0; q < layers.size(); ++q) {
    std::vector<double> y;
    for (double v : layers[q].values) y.push_back(std::log10(v));
    p.lines(steps, y, layers[q].name, layer_colour(q, layers.size()), 2.0);
  }
  const auto t = graphics::log10_ticks(lo, hi);
  const double a = std::log10(lo), b = std::log10(hi), span = b - a > 0 ? b - a : 1.0;
  p.y_ticks(t.positions, t.labels).y_limits(a - 0.05 * span, b + 0.45 * span);
  return p;
}
} // namespace

graphics::RPlot plot_gradient_flow(const std::vector<double>& steps, const std::vector<LayerTrace>& layers, const std::string& title) {
  auto p = log_lines(steps, layers, "plot_gradient_flow");
  std::size_t big = 0, small = 0;
  for (std::size_t q = 0; q < layers.size(); ++q) {
    if (layers[q].values.back() > layers[big].values.back()) big = q;
    if (layers[q].values.back() < layers[small].values.back()) small = q;
  }
  p.title(title)
      .subtitle(std::format("at step {}: largest {} {}, smallest {} {} (ratio {})", graphics::format_value(steps.back(), 6), layers[big].name,
                            std::format("{:.3g}", layers[big].values.back()), layers[small].name, std::format("{:.3g}", layers[small].values.back()),
                            std::format("{:.3g}", layers[big].values.back() / layers[small].values.back())))
      .x_label("step").y_label("gradient norm (log scale)");
  return p;
}

graphics::RPlot plot_update_ratios(const std::vector<double>& steps, const std::vector<LayerTrace>& layers, double reference, const std::string& title) {
  auto p = log_lines(steps, layers, "plot_update_ratios");
  std::size_t big = 0, small = 0;
  for (std::size_t q = 0; q < layers.size(); ++q) {
    if (layers[q].values.back() > layers[big].values.back()) big = q;
    if (layers[q].values.back() < layers[small].values.back()) small = q;
  }
  std::string sub = std::format("at step {}: {} {:.3g} to {} {:.3g}", graphics::format_value(steps.back(), 6), layers[small].name, layers[small].values.back(),
                                layers[big].name, layers[big].values.back());
  if (reference > 0) {
    p.lines({steps.front(), steps.back()}, {std::log10(reference), std::log10(reference)}, "reference", graphics::RGBA{100, 116, 139}, 1.2);
    sub += std::format("; reference {:.3g}", reference);
    // Make sure the reference is inside the view.
    double lo = std::log10(reference), hi = lo;
    for (const auto& l : layers)
      for (double v : l.values) lo = std::min(lo, std::log10(v)), hi = std::max(hi, std::log10(v));
    double lov = std::pow(10.0, lo), hiv = std::pow(10.0, hi);
    const auto t = graphics::log10_ticks(lov, hiv);
    p.y_ticks(t.positions, t.labels).y_limits(lo - 0.05 * (hi - lo + 1e-12), hi + 0.45 * (hi - lo + 1e-12));
  }
  p.title(title).subtitle(sub).x_label("step").y_label("|update| / |weight| (log scale)");
  return p;
}

graphics::RLayout plot_layer_histograms(const std::vector<std::string>& names, const std::vector<LayerSnapshot>& snaps, const std::vector<std::size_t>& units,
                                        std::size_t bins, const std::string& value_label) {
  if (names.empty() || snaps.empty()) throw std::invalid_argument("plot_layer_histograms: need layers and snapshots");
  if (bins == 0) throw std::invalid_argument("plot_layer_histograms: bins must be positive");
  if (!units.empty() && units.size() != names.size()) throw std::invalid_argument("plot_layer_histograms: one unit count per layer");
  for (const auto& s : snaps) {
    if (s.layers.size() != names.size()) throw std::invalid_argument("plot_layer_histograms: one value list per layer in every snapshot");
    for (std::size_t l = 0; l < names.size(); ++l) {
      if (s.layers[l].empty()) throw std::invalid_argument("plot_layer_histograms: empty value list");
      if (!units.empty() && (units[l] == 0 || s.layers[l].size() % units[l] != 0)) throw std::invalid_argument("plot_layer_histograms: values are not samples × units");
      for (double v : s.layers[l])
        if (!std::isfinite(v)) throw std::invalid_argument("plot_layer_histograms: values must be finite");
    }
  }
  const auto pal = graphics::class_palette();
  auto layout = graphics::RLayout::create(1, names.size());
  for (std::size_t l = 0; l < names.size(); ++l) {
    double lo = 1e300, hi = -1e300;
    for (const auto& s : snaps)
      for (double v : s.layers[l]) lo = std::min(lo, v), hi = std::max(hi, v);
    if (hi <= lo) hi = lo + 1;
    const double w = (hi - lo) / static_cast<double>(bins);
    auto p = graphics::RPlot::create();
    std::string zero_part = "zero", dead_part = "dead";
    std::size_t U = 0;
    double top = 0;
    for (std::size_t q = 0; q < snaps.size(); ++q) {
      const auto& v = snaps[q].layers[l];
      std::vector<double> c(bins, 0.0);
      std::size_t zeros = 0;
      for (double a : v) {
        ++c[std::min(bins - 1, static_cast<std::size_t>(std::floor((a - lo) / w)))];
        zeros += a == 0.0;
      }
      // Outline histogram: a step line through the bin edges.
      std::vector<double> x{lo}, y{0.0};
      for (std::size_t b = 0; b < bins; ++b) {
        const double d = c[b] / (static_cast<double>(v.size()) * w);
        top = std::max(top, d);
        x.push_back(lo + static_cast<double>(b) * w), y.push_back(d);
        x.push_back(lo + static_cast<double>(b + 1) * w), y.push_back(d);
      }
      x.push_back(hi), y.push_back(0.0);
      p.lines(x, y, snaps[q].label, pal[q % pal.size()], 1.8);
      zero_part += std::format("{} {:.1f}%", q ? " →" : "", 100.0 * static_cast<double>(zeros) / static_cast<double>(v.size()));
      if (!units.empty()) {
        U = units[l];
        const std::size_t N = v.size() / U;
        std::size_t dead = 0;
        for (std::size_t u = 0; u < U; ++u) {
          bool any = false;
          for (std::size_t i = 0; i < N && !any; ++i) any = v[i * U + u] > 0;
          dead += !any;
        }
        dead_part += std::format("{} {}", q ? " →" : "", dead);
      }
    }
    const std::string sub = units.empty() ? zero_part : std::format("{}; {} of {}", zero_part, dead_part, U);
    p.y_limits(0.0, 1.45 * (top > 0 ? top : 1.0)).title(names[l]).subtitle(sub).x_label(value_label).y_label("density");
    layout.add(p);
  }
  return layout;
}

} // namespace datamunge::stats
