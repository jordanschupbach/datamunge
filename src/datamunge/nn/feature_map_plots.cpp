/// @file feature_map_plots.cpp
/// @brief Kernel and feature-map sheets.

#include <datamunge/nn/feature_map_plots.hpp>

#include <algorithm>
#include <cmath>
#include <format>
#include <numeric>
#include <stdexcept>

namespace datamunge::nn {

namespace {
struct Map {
  std::size_t h, w, c;
  std::vector<double> v;  // H·W·C
};

Map host_map(const Tensor& t) {
  if (!t.defined() || !(t.dim() == 3 || (t.dim() == 4 && t.size(0) == 1)))
    throw std::invalid_argument("feature maps must be [H, W, C] or [1, H, W, C]");
  const auto o = t.dim() == 4 ? 1 : 0;
  Map m{static_cast<std::size_t>(t.size(o)), static_cast<std::size_t>(t.size(o + 1)), static_cast<std::size_t>(t.size(o + 2)), t.to_vector<double>()};
  if (m.h == 0 || m.w == 0 || m.c == 0) throw std::invalid_argument("feature maps must be nonempty");
  for (double x : m.v)
    if (!std::isfinite(x)) throw std::invalid_argument("feature maps must be finite");
  return m;
}

FeatureMapSelection select(const Map& m, std::size_t count) {
  std::vector<double> mean(m.c, 0.0);
  std::vector<bool> nonzero(m.c, false);
  FeatureMapSelection s;
  s.peak = m.v.empty() ? 0 : *std::max_element(m.v.begin(), m.v.end());
  for (std::size_t p = 0; p < m.h * m.w; ++p)
    for (std::size_t k = 0; k < m.c; ++k) {
      const double x = m.v[p * m.c + k];
      mean[k] += x / static_cast<double>(m.h * m.w);
      nonzero[k] = nonzero[k] || x != 0.0;
    }
  for (std::size_t k = 0; k < m.c; ++k) s.silent += !nonzero[k];
  std::vector<std::size_t> order(m.c);
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return mean[a] > mean[b]; });
  order.resize(std::min(count, m.c));
  s.channels = order;
  return s;
}
} // namespace

FeatureMapSelection select_feature_maps(const Tensor& activation, std::size_t count) { return select(host_map(activation), count); }

graphics::Diagram plot_conv_filters(const Tensor& kernel, int input_channel, std::size_t columns, const std::string& title) {
  if (!kernel.defined() || kernel.dim() != 4) throw std::invalid_argument("plot_conv_filters: kernel must be [kh, kw, in, out]");
  const auto kh = static_cast<std::size_t>(kernel.size(0)), kw = static_cast<std::size_t>(kernel.size(1)), in = static_cast<std::size_t>(kernel.size(2)),
             out = static_cast<std::size_t>(kernel.size(3));
  if (input_channel < -1 || input_channel >= static_cast<int>(in) || (input_channel == -1 && in != 1 && in != 3))
    throw std::invalid_argument("plot_conv_filters: choose an input channel unless the kernel has 1 or 3 inputs");
  const auto v = kernel.to_vector<double>();
  double peak = 0;
  for (std::size_t i = 0; i < v.size(); ++i) {
    if (!std::isfinite(v[i])) throw std::invalid_argument("plot_conv_filters: weights must be finite");
    if (input_channel < 0 || static_cast<int>((i / out) % in) == input_channel) peak = std::max(peak, std::abs(v[i]));
  }
  if (peak == 0) throw std::invalid_argument("plot_conv_filters: all shown weights are zero");
  const bool rgb = input_channel < 0 && in == 3;
  graphics::SheetRow row{.label = "", .note = "", .images = {}, .low = -peak, .high = peak,
                         .scale = rgb ? graphics::SheetScale::Grey : graphics::SheetScale::Signed};
  for (std::size_t f = 0; f < out; ++f) {
    graphics::SheetImage im{kh, kw, rgb ? 3u : 1u, {}, std::format("f{}", f)};
    for (std::size_t i = 0; i < kh; ++i)
      for (std::size_t j = 0; j < kw; ++j)
        for (std::size_t k = 0; k < (rgb ? 3u : 1u); ++k) {
          const std::size_t ch = rgb ? k : (input_channel < 0 ? 0 : static_cast<std::size_t>(input_channel));
          im.values.push_back(v[((i * kw + j) * in + ch) * out + f]);
        }
    row.images.push_back(std::move(im));
  }
  row.label = std::format("{}×{}{}", kh, kw, input_channel < 0 ? (rgb ? " RGB" : "") : std::format(" input {}", input_channel));
  row.note = std::format("shared peak |w| {:.3g}", peak);
  return graphics::image_sheet({row}, {.title = title, .columns = columns, .tile = 0.8, .max_side = 32, .label_width = 2.0});
}

graphics::Diagram plot_feature_maps(const std::vector<std::pair<std::string, Tensor>>& layers, std::size_t channels, const std::string& title) {
  if (layers.empty() || channels == 0) throw std::invalid_argument("plot_feature_maps: need layers and at least one channel");
  std::vector<graphics::SheetRow> rows;
  for (const auto& [name, t] : layers) {
    const auto m = host_map(t);
    const auto s = select(m, channels);
    const double lo = *std::min_element(m.v.begin(), m.v.end());
    graphics::SheetRow row{.label = name, .note = std::format("peak {:.4g}; {} of {} channels silent", s.peak, s.silent, m.c), .images = {},
                           .low = lo < 0 ? -std::max(std::abs(lo), s.peak) : 0.0, .high = s.peak > 0 ? s.peak : 1.0,
                           .scale = lo < 0 ? graphics::SheetScale::Signed : graphics::SheetScale::Heat};
    for (auto k : s.channels) {
      graphics::SheetImage im{m.h, m.w, 1, {}, std::format("c{}", k)};
      for (std::size_t p = 0; p < m.h * m.w; ++p) im.values.push_back(m.v[p * m.c + k]);
      row.images.push_back(std::move(im));
    }
    rows.push_back(std::move(row));
  }
  return graphics::image_sheet(rows, {.title = title, .columns = channels, .tile = 1.0, .max_side = 32, .label_width = 2.8});
}

} // namespace datamunge::nn
