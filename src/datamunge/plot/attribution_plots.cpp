/// @file attribution_plots.cpp
/// @brief Attribution overlays on a shared signed scale.

#include <datamunge/plot/attribution_plots.hpp>

#include <datamunge/plot/image_sheet.hpp>

#include <algorithm>
#include <cmath>
#include <format>
#include <stdexcept>

namespace datamunge::graphics {

namespace {
constexpr double kRed[3] = {0.80, 0.11, 0.15}, kBlue[3] = {0.13, 0.35, 0.80};

// Grey g blended with the signed colour at opacity |t| (t in [−1, 1]).
void blend(double g, double t, double* out) {
  const double* c = t >= 0 ? kRed : kBlue;
  const double a = std::min(1.0, std::abs(t));
  for (int k = 0; k < 3; ++k) out[k] = (1 - a) * g + a * c[k];
}
} // namespace

double attribution_scale(const AttributionMethod& m, double q) {
  if (!(q > 0 && q <= 1)) throw std::invalid_argument("attribution_scale: quantile must be in (0, 1]");
  std::vector<double> a;
  for (const auto& map : m.maps)
    for (double v : map) {
      if (!std::isfinite(v)) throw std::invalid_argument("attribution_scale: values must be finite");
      a.push_back(std::abs(v));
    }
  if (a.empty()) throw std::invalid_argument("attribution_scale: no values");
  std::sort(a.begin(), a.end());
  const double pos = q * static_cast<double>(a.size() - 1);
  const auto lo = static_cast<std::size_t>(std::floor(pos));
  const double s = a[lo] + (pos - static_cast<double>(lo)) * (a[std::min(lo + 1, a.size() - 1)] - a[lo]);
  return s > 0 ? s : 1.0;
}

Diagram plot_attribution_overlays(const std::vector<std::vector<double>>& inputs, std::size_t H, std::size_t W, const std::vector<AttributionMethod>& methods,
                                  const AttributionOverlayOptions& o) {
  const std::size_t N = inputs.size();
  if (N == 0 || H == 0 || W == 0 || methods.empty()) throw std::invalid_argument("plot_attribution_overlays: need inputs, a size and methods");
  if (!o.input_labels.empty() && o.input_labels.size() != N) throw std::invalid_argument("plot_attribution_overlays: one label per input");
  for (const auto& im : inputs) {
    if (im.size() != H * W) throw std::invalid_argument("plot_attribution_overlays: inputs must be height × width");
    for (double v : im)
      if (!std::isfinite(v)) throw std::invalid_argument("plot_attribution_overlays: inputs must be finite");
  }
  for (const auto& m : methods) {
    if (m.maps.size() != N) throw std::invalid_argument("plot_attribution_overlays: each method needs one map per input");
    for (const auto& map : m.maps)
      if (map.size() != H * W) throw std::invalid_argument("plot_attribution_overlays: maps must be height × width");
  }
  const auto label = [&](std::size_t i) { return o.input_labels.empty() ? std::to_string(i) : o.input_labels[i]; };
  std::vector<SheetRow> rows;
  SheetRow first{.label = "input", .note = "", .images = {}, .low = 0, .high = 1, .scale = SheetScale::Grey};
  for (std::size_t i = 0; i < N; ++i) {
    SheetImage im{H, W, 1, {}, label(i)};
    for (double v : inputs[i]) im.values.push_back(std::clamp(v, 0.0, 1.0));
    first.images.push_back(std::move(im));
  }
  rows.push_back(std::move(first));
  for (const auto& m : methods) {
    const double s = attribution_scale(m, o.quantile);
    double mass = 0, over = 0;
    SheetRow row{.label = m.name, .note = "", .images = {}, .low = 0, .high = 1, .scale = SheetScale::Grey};
    for (std::size_t i = 0; i < N; ++i) {
      SheetImage im{H, W, 3, std::vector<double>(H * W * 3), label(i)};
      for (std::size_t p = 0; p < H * W; ++p) {
        const double a = m.maps[i][p];
        mass += std::abs(a), over += std::max(0.0, std::abs(a) - s);
        blend(std::clamp(inputs[i][p], 0.0, 1.0), a / s, &im.values[3 * p]);
      }
      row.images.push_back(std::move(im));
    }
    row.note = std::format("scale {:.3g}; {:.1f}% clipped", s, mass > 0 ? 100.0 * over / mass : 0.0);
    rows.push_back(std::move(row));
  }
  const ImageSheetOptions so{.title = o.title, .columns = N, .tile = 1.0, .max_side = o.max_side, .label_width = 3.0};
  auto d = image_sheet(rows, so);
  // Colour bar under the sheet: −1 (blue) … 0 (the input grey) … +1 (red), over mid grey.
  const double T = so.tile, gap = 0.12 * T, caption = 0.34;
  double y = o.title.empty() ? 0.0 : -0.25;
  y -= static_cast<double>(rows.size()) * (T + gap + caption + 0.15) + 0.1;
  const std::size_t steps = 101;
  std::vector<RGB> bar;
  for (std::size_t k = 0; k < steps; ++k) {
    double c[3];
    blend(0.5, -1.0 + 2.0 * static_cast<double>(k) / static_cast<double>(steps - 1), c);
    bar.push_back(RGB{static_cast<int>(std::lround(255 * c[0])), static_cast<int>(std::lround(255 * c[1])), static_cast<int>(std::lround(255 * c[2]))});
  }
  const double x0 = so.label_width, width = std::min(4.0, static_cast<double>(N) * (T + gap));
  d.raster({x0, y}, width / static_cast<double>(steps), 0.18, steps, bar);
  d.label({x0, y - 0.35}, "−scale", 11, RGB{71, 85, 105}).label({x0 + width / 2, y - 0.35}, "0", 11, RGB{71, 85, 105}).label({x0 + width, y - 0.35}, "+scale", 11, RGB{71, 85, 105});
  d.label({x0 - 1.4, y - 0.09}, o.value_label + " / scale", 11, RGB{71, 85, 105});
  return d;
}

} // namespace datamunge::graphics
