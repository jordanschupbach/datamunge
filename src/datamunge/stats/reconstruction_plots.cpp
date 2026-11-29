/// @file reconstruction_plots.cpp
/// @brief Reconstruction-error curves and image grids.

#include <datamunge/stats/reconstruction_plots.hpp>

#include <datamunge/plot/heatmap.hpp>
#include <datamunge/plot/palette.hpp>

#include <algorithm>
#include <format>
#include <stdexcept>

namespace datamunge::stats {

ReconstructionCurve reconstruction_error_curve(const std::string& name, const linalg::DenseMatrix<double>& X,
                                               const std::function<linalg::DenseMatrix<double>(std::size_t)>& reconstruct,
                                               const std::vector<std::size_t>& ks) {
  const std::size_t n = X.rows(), p = X.cols();
  if (n == 0 || p == 0) throw std::invalid_argument("reconstruction_error_curve: empty data");
  if (ks.empty()) throw std::invalid_argument("reconstruction_error_curve: no component counts");
  double total = 0;
  for (std::size_t c = 0; c < p; ++c) {
    double m = 0;
    for (std::size_t i = 0; i < n; ++i) m += X(i, c);
    m /= static_cast<double>(n);
    for (std::size_t i = 0; i < n; ++i) total += (X(i, c) - m) * (X(i, c) - m);
  }
  if (total <= 0) throw std::invalid_argument("reconstruction_error_curve: data are constant");
  ReconstructionCurve out{name, ks, {}};
  for (auto k : ks) {
    const auto R = reconstruct(k);
    if (R.rows() != n || R.cols() != p) throw std::invalid_argument("reconstruction_error_curve: reconstruction has the wrong shape");
    double sse = 0;
    for (std::size_t i = 0; i < n; ++i)
      for (std::size_t c = 0; c < p; ++c) sse += (X(i, c) - R(i, c)) * (X(i, c) - R(i, c));
    out.relative_error.push_back(sse / total);
  }
  return out;
}

graphics::RPlot plot_reconstruction_error(const std::vector<ReconstructionCurve>& curves, double threshold) {
  if (curves.empty()) throw std::invalid_argument("plot_reconstruction_error: no curves");
  const auto pal = graphics::class_palette();
  auto plot = graphics::RPlot::create();
  std::string sub = std::format("below {}%: ", graphics::format_value(100 * threshold, 3));
  double kmin = 1e300, kmax = 0, top = threshold;
  for (std::size_t c = 0; c < curves.size(); ++c) {
    const auto& cv = curves[c];
    if (cv.components.empty() || cv.components.size() != cv.relative_error.size()) throw std::invalid_argument("plot_reconstruction_error: empty or misaligned curve");
    std::vector<double> k(cv.components.begin(), cv.components.end());
    plot.lines(k, cv.relative_error, cv.name, pal[c % pal.size()], 2.0).points(k, cv.relative_error, pal[c % pal.size()], 3.0);
    std::string pick = "none";
    for (std::size_t q = 0; q < k.size(); ++q)
      if (cv.relative_error[q] < threshold) { pick = std::format("k = {}", cv.components[q]); break; }
    sub += std::format("{}{} {}", c ? "; " : "", cv.name, pick);
    kmin = std::min(kmin, k.front()), kmax = std::max(kmax, k.back());
    for (double v : cv.relative_error) top = std::max(top, v);
  }
  plot.lines({kmin, kmax}, {threshold, threshold}, graphics::RGBA{148, 163, 184}, 1.0)
      .y_limits(0.0, 1.25 * top).title("Reconstruction error").subtitle(sub).x_label("components retained").y_label("relative squared error");
  return plot;
}

graphics::RLayout plot_image_grid(const std::vector<std::vector<double>>& images, std::size_t width, const std::vector<std::string>& titles, std::size_t columns) {
  if (images.empty() || width == 0) throw std::invalid_argument("plot_image_grid: need images and a positive width");
  const std::size_t len = images.front().size();
  if (len == 0 || len % width != 0) throw std::invalid_argument("plot_image_grid: image length must be a multiple of width");
  if (titles.size() != images.size()) throw std::invalid_argument("plot_image_grid: one title per image");
  double lo = 1e300, hi = -1e300;
  for (const auto& im : images) {
    if (im.size() != len) throw std::invalid_argument("plot_image_grid: images differ in size");
    for (double v : im) lo = std::min(lo, v), hi = std::max(hi, v);
  }
  if (hi <= lo) hi = lo + 1;
  const std::size_t h = len / width, cols = std::max<std::size_t>(1, std::min(columns, images.size()));
  auto layout = graphics::RLayout::create((images.size() + cols - 1) / cols, cols);
  for (std::size_t q = 0; q < images.size(); ++q) {
    std::vector<std::vector<double>> z(h, std::vector<double>(width));
    for (std::size_t r = 0; r < h; ++r)
      for (std::size_t c = 0; c < width; ++c) z[r][c] = images[q][r * width + c];
    graphics::HeatmapOptions o;
    o.scale = graphics::ColorScale::sequential(lo, hi, {{255, 255, 255}, {17, 24, 39}});
    o.color_bar = false;
    o.cell_border = {255, 255, 255, 0.0};
    auto p = graphics::heatmap(z, o);
    p.x_ticks({0.0}, {""}).y_ticks({0.0}, {""}).title(titles[q]).x_label("").y_label("");
    layout.add(p);
  }
  return layout;
}

} // namespace datamunge::stats
