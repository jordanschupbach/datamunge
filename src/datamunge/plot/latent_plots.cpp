/// @file latent_plots.cpp
/// @brief Latent lattices and interpolation.

#include <datamunge/plot/latent_plots.hpp>

#include <algorithm>
#include <cmath>
#include <format>
#include <stdexcept>

namespace datamunge::graphics {

namespace {
// Signed numbers use a true minus sign so negative ticks read cleanly.
std::string tick(double v) {
  std::string s = std::format("{:g}", std::abs(v) < 1e-12 ? 0.0 : v);
  return s.starts_with('-') ? "−" + s.substr(1) : s;
}
} // namespace

std::vector<std::vector<double>> interpolate_codes(const std::vector<double>& a, const std::vector<double>& b, std::size_t steps, bool spherical) {
  if (a.empty() || a.size() != b.size() || steps < 2) throw std::invalid_argument("interpolate_codes: need equal nonempty codes and steps >= 2");
  double dot = 0, na = 0, nb = 0;
  for (std::size_t j = 0; j < a.size(); ++j) {
    if (!std::isfinite(a[j]) || !std::isfinite(b[j])) throw std::invalid_argument("interpolate_codes: values must be finite");
    dot += a[j] * b[j], na += a[j] * a[j], nb += b[j] * b[j];
  }
  const double cosine = na > 0 && nb > 0 ? std::clamp(dot / std::sqrt(na * nb), -1.0, 1.0) : 1.0;
  const double omega = std::acos(cosine);
  const bool slerp = spherical && std::sin(omega) > 1e-9;
  std::vector<std::vector<double>> out;
  for (std::size_t s = 0; s < steps; ++s) {
    const double t = static_cast<double>(s) / static_cast<double>(steps - 1);
    const double wa = slerp ? std::sin((1 - t) * omega) / std::sin(omega) : 1 - t, wb = slerp ? std::sin(t * omega) / std::sin(omega) : t;
    std::vector<double> z(a.size());
    for (std::size_t j = 0; j < a.size(); ++j) z[j] = wa * a[j] + wb * b[j];
    out.push_back(std::move(z));
  }
  return out;
}

Diagram plot_latent_grid(const std::vector<std::vector<double>>& images, std::size_t H, std::size_t W, const std::vector<double>& x,
                         const std::vector<double>& y, const std::string& title, const std::vector<std::string>& axis_labels, std::size_t levels) {
  if (x.empty() || y.empty() || H == 0 || W == 0 || images.size() != x.size() * y.size() || axis_labels.size() != 2)
    throw std::invalid_argument("plot_latent_grid: need one image per lattice point and two axis labels");
  const double unit = 64, T = 0.62, gap = 0.04;
  Diagram d(unit, 1100);
  const std::size_t C = x.size(), R = y.size();
  for (std::size_t r = 0; r < R; ++r)
    for (std::size_t c = 0; c < C; ++c) {
      const auto& im = images[r * C + c];
      if (im.size() != H * W) throw std::invalid_argument("plot_latent_grid: images must be height × width");
      std::vector<RGB> cells;
      for (double v : im) {
        if (!std::isfinite(v)) throw std::invalid_argument("plot_latent_grid: values must be finite");
        // Rounded to `levels` grey steps so equal neighbours merge and the SVG stays small.
        const double t = std::clamp(v, 0.0, 1.0), q = levels > 1 ? std::round(t * double(levels - 1)) / double(levels - 1) : t;
        const int g = static_cast<int>(std::lround(255 * q));
        cells.push_back(RGB{g, g, g});
      }
      const double left = static_cast<double>(c) * (T + gap), top = static_cast<double>(r + 1) * (T + gap) - gap;
      d.raster({left, top}, T / static_cast<double>(W), T / static_cast<double>(H), W, std::move(cells));
    }
  const RGB ink{71, 85, 105};
  for (std::size_t c = 0; c < C; ++c) d.label({static_cast<double>(c) * (T + gap) + T / 2, -0.2}, tick(x[c]), 11, ink);
  for (std::size_t r = 0; r < R; ++r) d.label({-0.3, static_cast<double>(r) * (T + gap) + T / 2}, tick(y[r]), 11, ink);
  const double w = static_cast<double>(C) * (T + gap) - gap, h = static_cast<double>(R) * (T + gap) - gap;
  d.label({w / 2, -0.55}, axis_labels[0] + " →", 13, ink).label({-0.8, h / 2}, axis_labels[1] + " ↑", 13, ink);
  if (!title.empty()) d.label({w / 2, h + 0.4}, title, 18);
  return d;
}

} // namespace datamunge::graphics
