/// @file generative_monitors.cpp
/// @brief GAN loss and sample monitors.

#include <datamunge/plot/generative_monitors.hpp>

#include <datamunge/plot/heatmap.hpp>
#include <datamunge/plot/image_sheet.hpp>

#include <algorithm>
#include <cmath>
#include <format>
#include <numbers>
#include <numeric>
#include <stdexcept>

namespace datamunge::graphics {

std::vector<double> moving_average(const std::vector<double>& v, std::size_t w) {
  if (w == 0) throw std::invalid_argument("moving_average: window must be positive");
  std::vector<double> out(v.size());
  double s = 0;
  for (std::size_t i = 0; i < v.size(); ++i) {
    s += v[i];
    if (i >= w) s -= v[i - w];
    out[i] = s / static_cast<double>(std::min(i + 1, w));
  }
  return out;
}

RLayout plot_gan_losses(const std::vector<double>& d, const std::vector<double>& g, std::size_t window, const GanMetric& metric) {
  if (d.empty() || d.size() != g.size()) throw std::invalid_argument("plot_gan_losses: need equal nonempty loss series");
  for (std::size_t i = 0; i < d.size(); ++i)
    if (!std::isfinite(d[i]) || !std::isfinite(g[i])) throw std::invalid_argument("plot_gan_losses: losses must be finite");
  if (metric.steps.size() != metric.values.size()) throw std::invalid_argument("plot_gan_losses: one metric value per step");
  window = std::min(window, d.size());
  if (window == 0) throw std::invalid_argument("plot_gan_losses: window must be positive");
  std::vector<double> x(d.size());
  std::iota(x.begin(), x.end(), 1.0);
  const RGBA blue{37, 99, 235}, red{220, 38, 38}, grey{100, 116, 139};
  const auto md = moving_average(d, window), mg = moving_average(g, window);
  auto p = RPlot::create();
  p.lines(x, d, "", RGBA{37, 99, 235, 0.25}, 1.0).lines(x, g, "", RGBA{220, 38, 38, 0.25}, 1.0);
  p.lines(x, md, std::format("D ({}-step mean)", window), blue, 2.4).lines(x, mg, std::format("G ({}-step mean)", window), red, 2.4);
  const double dref = 2 * std::numbers::ln2, gref = std::numbers::ln2;
  p.lines({x.front(), x.back()}, {dref, dref}, "balanced D", grey, 1.0).lines({x.front(), x.back()}, {gref, gref}, "balanced G", RGBA{148, 163, 184}, 1.0);
  double hi = std::max({*std::max_element(d.begin(), d.end()), *std::max_element(g.begin(), g.end()), dref});
  p.y_limits(0, 1.35 * hi);
  const double last_d = std::accumulate(d.end() - static_cast<std::ptrdiff_t>(window), d.end(), 0.0) / static_cast<double>(window),
               last_g = std::accumulate(g.end() - static_cast<std::ptrdiff_t>(window), g.end(), 0.0) / static_cast<double>(window);
  p.title("Adversarial losses")
      .subtitle(std::format("last {} steps: D {}, G {}; balanced game D 1.386, G 0.693", window, format_value(last_d, 3), format_value(last_g, 3)))
      .x_label("step").y_label("loss");
  const bool two = !metric.values.empty();
  auto layout = RLayout::create(1, two ? 2 : 1);
  layout.add(p);
  if (two) {
    for (double v : metric.values)
      if (!std::isfinite(v)) throw std::invalid_argument("plot_gan_losses: metric values must be finite");
    auto q = RPlot::create();
    q.lines(metric.steps, metric.values, metric.name, RGBA{22, 163, 74}, 2.2).points(metric.steps, metric.values, "", RGBA{22, 163, 74}, 6);
    const auto best = std::min_element(metric.values.begin(), metric.values.end()) - metric.values.begin();
    q.title(metric.name)
        .subtitle(std::format("{} → {}; lowest at step {}", format_value(metric.values.front(), 4), format_value(metric.values.back(), 4),
                              format_value(metric.steps[static_cast<std::size_t>(best)], 6)))
        .x_label("step").y_label(metric.name).x_limits(0, x.back());
    layout.add(q);
  }
  return layout;
}

Diagram plot_samples_by_epoch(const std::vector<std::vector<std::vector<double>>>& samples, std::size_t H, std::size_t W,
                              const std::vector<std::string>& labels, const std::string& title) {
  if (samples.empty() || samples.size() != labels.size() || samples[0].empty() || H == 0 || W == 0)
    throw std::invalid_argument("plot_samples_by_epoch: need one label per row and nonempty rows");
  const std::size_t S = samples[0].size(), P = H * W;
  std::vector<SheetRow> rows;
  for (std::size_t r = 0; r < samples.size(); ++r) {
    if (samples[r].size() != S) throw std::invalid_argument("plot_samples_by_epoch: every row needs the same number of samples");
    SheetRow row{.label = labels[r], .note = "", .images = {}, .low = 0, .high = 1};
    double sd = 0, change = 0;
    for (std::size_t k = 0; k < P; ++k) {
      double m = 0;
      for (std::size_t s = 0; s < S; ++s) {
        if (samples[r][s].size() != P) throw std::invalid_argument("plot_samples_by_epoch: images must be height × width");
        if (!std::isfinite(samples[r][s][k])) throw std::invalid_argument("plot_samples_by_epoch: values must be finite");
        m += samples[r][s][k] / static_cast<double>(S);
      }
      double ss = 0;
      for (std::size_t s = 0; s < S; ++s) ss += (samples[r][s][k] - m) * (samples[r][s][k] - m);
      sd += std::sqrt(ss / static_cast<double>(S)) / static_cast<double>(P);
      if (r)
        for (std::size_t s = 0; s < S; ++s) change += std::abs(samples[r][s][k] - samples[r - 1][s][k]) / static_cast<double>(S * P);
    }
    // {:.3g} keeps tiny spreads visible (6.7e-05) instead of rounding them to 0.
    row.note = r ? std::format("SD {:.3g}; change {:.3g}", sd, change) : std::format("SD {:.3g}", sd);
    for (std::size_t s = 0; s < S; ++s) row.images.push_back({H, W, 1, samples[r][s], ""});
    rows.push_back(std::move(row));
  }
  return image_sheet(rows, {.title = title, .columns = S, .tile = 0.85, .max_side = 32, .label_width = 2.4});
}

} // namespace datamunge::graphics
