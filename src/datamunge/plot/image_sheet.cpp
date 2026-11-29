/// @file image_sheet.cpp
/// @brief Labelled image sheets drawn as diagrams.

#include <datamunge/plot/image_sheet.hpp>

#include <datamunge/plot/heatmap.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace datamunge::graphics {

namespace {
void validate(const SheetImage& im) {
  if (im.height == 0 || im.width == 0 || (im.channels != 1 && im.channels != 3) || im.values.size() != im.height * im.width * im.channels)
    throw std::invalid_argument("image_sheet: image values must be height × width × channels (1 or 3)");
  for (double v : im.values)
    if (!std::isfinite(v)) throw std::invalid_argument("image_sheet: values must be finite");
}

// Position in [0, 1] on the scale, rounded to one of `levels` steps (0: continuous).
double level(double v, double lo, double hi, std::size_t levels) {
  const double t = std::clamp((v - lo) / (hi - lo), 0.0, 1.0);
  return levels > 1 ? std::round(t * static_cast<double>(levels - 1)) / static_cast<double>(levels - 1) : t;
}
int byte(double t) { return static_cast<int>(std::lround(255.0 * t)); }
} // namespace

SheetImage pool_image(const SheetImage& im, std::size_t max_side) {
  if (max_side == 0) throw std::invalid_argument("pool_image: max_side must be positive");
  validate(im);
  const std::size_t f = std::max((im.height + max_side - 1) / max_side, (im.width + max_side - 1) / max_side);
  if (f <= 1) return im;
  SheetImage out{(im.height + f - 1) / f, (im.width + f - 1) / f, im.channels, {}, im.label};
  out.values.assign(out.height * out.width * im.channels, 0.0);
  for (std::size_t r = 0; r < out.height; ++r)
    for (std::size_t c = 0; c < out.width; ++c)
      for (std::size_t k = 0; k < im.channels; ++k) {
        double s = 0;
        std::size_t n = 0;
        for (std::size_t i = r * f; i < std::min(im.height, (r + 1) * f); ++i)
          for (std::size_t j = c * f; j < std::min(im.width, (c + 1) * f); ++j) s += im.values[(i * im.width + j) * im.channels + k], ++n;
        out.values[(r * out.width + c) * im.channels + k] = s / static_cast<double>(n);
      }
  return out;
}

Diagram image_sheet(const std::vector<SheetRow>& rows, const ImageSheetOptions& o) {
  if (o.columns == 0 || o.max_side == 0 || !(o.tile > 0)) throw std::invalid_argument("image_sheet: columns, max_side and tile must be positive");
  std::size_t total = 0;
  for (const auto& r : rows) {
    if (!(r.high > r.low) || !std::isfinite(r.low) || !std::isfinite(r.high)) throw std::invalid_argument("image_sheet: each row needs finite low < high");
    for (const auto& im : r.images) validate(im);
    total += r.images.size();
  }
  if (total == 0) throw std::invalid_argument("image_sheet: no images");
  const double unit = 64, T = o.tile, gap = 0.12 * T, caption = 0.34, x0 = o.label_width;
  Diagram d(unit, 1400);
  double y = 0;
  if (!o.title.empty()) d.label({x0 + 0.5 * static_cast<double>(o.columns) * (T + gap), y + 0.35}, o.title, 20), y -= 0.25;
  for (const auto& row : rows) {
    const std::size_t lines = std::max<std::size_t>(1, (row.images.size() + o.columns - 1) / o.columns);
    const double row_top = y;
    // Colour mapping for this row.
    const double m = std::max(std::abs(row.low), std::abs(row.high));
    const ColorScale signed_scale = ColorScale::diverging(-m, m, 0.0), heat = ColorScale::sequential(row.low, row.high);
    for (std::size_t q = 0; q < row.images.size(); ++q) {
      const auto im = pool_image(row.images[q], o.max_side);
      const double left = x0 + static_cast<double>(q % o.columns) * (T + gap);
      const double top = row_top - static_cast<double>(q / o.columns) * (T + gap + caption);
      const double cw = T / static_cast<double>(im.width), ch = T / static_cast<double>(im.height);
      const auto colour = [&](std::size_t i, std::size_t j) -> RGB {
        const double* v = &im.values[(i * im.width + j) * im.channels];
        const std::size_t L = o.levels;
        if (im.channels == 3) return RGB{byte(level(v[0], row.low, row.high, L)), byte(level(v[1], row.low, row.high, L)), byte(level(v[2], row.low, row.high, L))};
        if (row.scale == SheetScale::Signed) return signed_scale(-m + 2 * m * level(v[0], -m, m, L));
        if (row.scale == SheetScale::Heat) return heat(row.low + (row.high - row.low) * level(v[0], row.low, row.high, L));
        const auto g = byte(level(v[0], row.low, row.high, L));
        return RGB{g, g, g};
      };
      std::vector<RGB> cells;
      cells.reserve(im.height * im.width);
      for (std::size_t i = 0; i < im.height; ++i)
        for (std::size_t j = 0; j < im.width; ++j) cells.push_back(colour(i, j));
      d.raster({left, top}, cw, ch, im.width, std::move(cells));
      d.path({{left, top}, {left + T, top}, {left + T, top - T}, {left, top - T}, {left, top}}, DiagramStroke{RGB{148, 163, 184}, 0.6});
      if (!row.images[q].label.empty()) d.label({left + T / 2, top - T - caption * 0.55}, row.images[q].label, 11, RGB{71, 85, 105});
    }
    if (!row.label.empty()) d.label({x0 / 2 - 0.05, row_top - T * 0.35}, row.label, 14);
    if (!row.note.empty()) d.label({x0 / 2 - 0.05, row_top - T * 0.35 - 0.3}, row.note, 10, RGB{100, 116, 139});
    y = row_top - static_cast<double>(lines) * (T + gap + caption) - 0.15;
  }
  return d;
}

} // namespace datamunge::graphics
