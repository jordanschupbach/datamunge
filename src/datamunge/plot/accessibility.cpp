/// @file accessibility.cpp
/// @brief Implementation of the figure accessibility checks.

#include <datamunge/plot/accessibility.hpp>

#include <datamunge/plot/heatmap.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <format>
#include <stdexcept>

namespace datamunge::graphics {

namespace {
double to_linear(int c) {
  const double v = std::clamp(c, 0, 255) / 255.0;
  return v <= 0.04045 ? v / 12.92 : std::pow((v + 0.055) / 1.055, 2.4);
}
int to_srgb(double v) {
  v = std::clamp(v, 0.0, 1.0);
  const double s = v <= 0.0031308 ? 12.92 * v : 1.055 * std::pow(v, 1 / 2.4) - 0.055;
  return static_cast<int>(std::lround(255 * s));
}
std::array<double, 3> to_lab(RGBA c) {
  const double r = to_linear(c.r), g = to_linear(c.g), b = to_linear(c.b);
  const double x = (0.4124 * r + 0.3576 * g + 0.1805 * b) / 0.95047, y = 0.2126 * r + 0.7152 * g + 0.0722 * b,
               z = (0.0193 * r + 0.1192 * g + 0.9505 * b) / 1.08883;
  const auto f = [](double t) { return t > 0.008856 ? std::cbrt(t) : 7.787 * t + 16.0 / 116; };
  return {116 * f(y) - 16, 500 * (f(x) - f(y)), 200 * (f(y) - f(z))};
}
std::string kind_name(DataSeries::Kind k) {
  switch (k) {
    case DataSeries::Kind::Scatter: return "points";
    case DataSeries::Kind::Line: return "line";
    case DataSeries::Kind::Bar: return "bars";
    case DataSeries::Kind::Box: return "box";
    case DataSeries::Kind::Polygon: return "polygon";
    case DataSeries::Kind::Text: return "text";
    case DataSeries::Kind::Segment: return "segments";
  }
  return "layer";
}
}  // namespace

RGBA simulate_color_vision(RGBA c, ColorVision v) {
  static constexpr double protan[3][3]{{0.152286, 1.052583, -0.204868}, {0.114503, 0.786281, 0.099216}, {-0.003882, -0.048116, 1.051998}};
  static constexpr double deutan[3][3]{{0.367322, 0.860646, -0.227968}, {0.280085, 0.672501, 0.047413}, {-0.011820, 0.042940, 0.968881}};
  static constexpr double tritan[3][3]{{1.255528, -0.076749, -0.178779}, {-0.078411, 0.930809, 0.147602}, {0.004733, 0.691367, 0.303900}};
  const double l[3]{to_linear(c.r), to_linear(c.g), to_linear(c.b)};
  double o[3]{l[0], l[1], l[2]};
  const double(*m)[3] = v == ColorVision::Protanopia ? protan : v == ColorVision::Deuteranopia ? deutan : v == ColorVision::Tritanopia ? tritan : nullptr;
  if (m)
    for (int i = 0; i < 3; ++i) o[i] = m[i][0] * l[0] + m[i][1] * l[1] + m[i][2] * l[2];
  if (v == ColorVision::Greyscale) o[0] = o[1] = o[2] = 0.2126 * l[0] + 0.7152 * l[1] + 0.0722 * l[2];
  return RGBA{to_srgb(o[0]), to_srgb(o[1]), to_srgb(o[2]), c.alpha};
}

double color_difference(RGBA a, RGBA b) {
  const auto p = to_lab(a), q = to_lab(b);
  return std::hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]);
}

std::vector<PaletteCheck> palette_check(const std::vector<RGBA>& palette) {
  if (palette.size() < 2) throw std::invalid_argument("palette_check: need at least two colours");
  std::vector<PaletteCheck> out;
  for (auto v : {ColorVision::Normal, ColorVision::Protanopia, ColorVision::Deuteranopia, ColorVision::Tritanopia, ColorVision::Greyscale}) {
    PaletteCheck c{v, INFINITY, 0, 1};
    for (std::size_t i = 0; i < palette.size(); ++i)
      for (std::size_t j = i + 1; j < palette.size(); ++j) {
        const double d = color_difference(simulate_color_vision(palette[i], v), simulate_color_vision(palette[j], v));
        if (d < c.min_difference) c.min_difference = d, c.first = i, c.second = j;
      }
    out.push_back(c);
  }
  return out;
}

std::string describe(const Plot& p) {
  std::string s;
  if (!p.title_text().empty()) s += p.title_text() + ". ";
  if (!p.subtitle_text().empty()) s += p.subtitle_text() + ". ";
  double xlo = INFINITY, xhi = -INFINITY, ylo = INFINITY, yhi = -INFINITY;
  for (const auto& l : p.series()) {
    if (l.kind == DataSeries::Kind::Text) continue;
    for (double x : l.x)
      if (std::isfinite(x)) xlo = std::min(xlo, x), xhi = std::max(xhi, x);
    for (double y : l.y)
      if (std::isfinite(y)) ylo = std::min(ylo, y), yhi = std::max(yhi, y);
  }
  if (p.has_x_limits()) xlo = p.x_min(), xhi = p.x_max();
  if (p.has_y_limits()) ylo = p.y_min(), yhi = p.y_max();
  const auto axis = [](const char* name, const std::string& label, double lo, double hi) {
    std::string a = std::format("{} axis", name);
    if (!label.empty()) a += std::format(" \"{}\"", label);
    if (std::isfinite(lo) && std::isfinite(hi)) a += std::format(" from {} to {}", format_value(lo, 3), format_value(hi, 3));
    return a;
  };
  if (!p.axes_hidden()) s += axis("x", p.x_label_text(), xlo, xhi) + "; " + axis("y", p.y_label_text(), ylo, yhi) + ". ";
  std::vector<std::string> layers;
  std::size_t unnamed = 0;
  for (const auto& l : p.series()) {
    if (l.label.empty() || l.kind == DataSeries::Kind::Text) {
      ++unnamed;
      continue;
    }
    layers.push_back(std::format("{} \"{}\" ({})", kind_name(l.kind), l.label, l.x.size()));
  }
  if (!layers.empty() || unnamed) {
    s += "Layers: ";
    const std::size_t shown = std::min<std::size_t>(layers.size(), 8);
    for (std::size_t k = 0; k < shown; ++k) s += (k ? ", " : "") + layers[k];
    if (layers.size() > shown) s += std::format(", and {} more named", layers.size() - shown);
    if (unnamed) s += std::format("{}{} unlabelled layer{}", layers.empty() ? "" : "; ", unnamed, unnamed == 1 ? "" : "s");
    s += ".";
  }
  while (!s.empty() && s.back() == ' ') s.pop_back();
  return s;
}

std::string describe(const RLayout& l) {
  std::string s;
  if (!l.title_text().empty()) s += l.title_text() + ". ";
  s += std::format("{} panel{}.", l.panel_count(), l.panel_count() == 1 ? "" : "s");
  for (std::size_t k = 0; k < l.panel_count(); ++k) s += std::format(" Panel {}: {}", k + 1, describe(l.panel(k)));
  return s;
}

}  // namespace datamunge::graphics
