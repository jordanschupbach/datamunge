/// @file occlusion_plots.cpp
/// @brief Occlusion sensitivity sheets.

#include <datamunge/nn/occlusion_plots.hpp>

#include <algorithm>
#include <cmath>
#include <format>
#include <stdexcept>

namespace datamunge::nn {

graphics::Diagram plot_occlusion(const Tensor& input_tensor, const models::OcclusionOutput& out, const std::vector<std::string>& labels, const std::string& title) {
  if (out.patches < 1 || out.n < 1 || !out.drops.defined() || !out.pixel_mean.defined() || !out.rectangles.defined() || !out.occluded_inputs.defined())
    throw std::invalid_argument("plot_occlusion: unpopulated occlusion result");
  const std::size_t N = static_cast<std::size_t>(out.n), H = static_cast<std::size_t>(out.h), W = static_cast<std::size_t>(out.w),
                    C = static_cast<std::size_t>(out.c), P = static_cast<std::size_t>(out.patches);
  if (!labels.empty() && labels.size() != N) throw std::invalid_argument("plot_occlusion: one label per input");
  const auto label = [&](std::size_t i) { return labels.empty() ? std::to_string(i) : labels[i]; };
  const auto drops = out.drops.to_vector<double>();        // [P, N]
  const auto means = out.pixel_mean.to_vector<double>();   // [N, H, W]
  const auto rect = out.rectangles.to_vector<int>();       // [P, 4] top, left, height, width
  if (!input_tensor.defined() || input_tensor.dim() != 4 || input_tensor.size(0) != out.n || input_tensor.size(1) != out.h ||
      input_tensor.size(2) != out.w || input_tensor.size(3) != out.c)
    throw std::invalid_argument("plot_occlusion: input must be the [N, H, W, C] batch that was occluded");
  const auto input = input_tensor.to_vector<double>();
  // Patch anchors form a grid: distinct tops × distinct lefts.
  std::vector<int> tops, lefts;
  for (std::size_t p = 0; p < P; ++p) tops.push_back(rect[4 * p]), lefts.push_back(rect[4 * p + 1]);
  std::sort(tops.begin(), tops.end()), tops.erase(std::unique(tops.begin(), tops.end()), tops.end());
  std::sort(lefts.begin(), lefts.end()), lefts.erase(std::unique(lefts.begin(), lefts.end()), lefts.end());
  double M = 0, best = -1e300;
  std::size_t best_case = 0;
  for (std::size_t p = 0; p < P; ++p)
    for (std::size_t i = 0; i < N; ++i) {
      M = std::max(M, std::abs(drops[p * N + i]));
      if (drops[p * N + i] > best) best = drops[p * N + i], best_case = i;
    }
  if (M == 0) M = 1;
  double lo = 1e300, hi = -1e300;
  for (double v : input) lo = std::min(lo, v), hi = std::max(hi, v);
  if (hi <= lo) hi = lo + 1;
  graphics::SheetRow in_row{.label = "input", .note = "", .images = {}, .low = lo, .high = hi, .scale = graphics::SheetScale::Grey};
  graphics::SheetRow grid{.label = "drop by patch", .note = std::format("±{:.3g}; largest drop {:.3g} ({})", M, best, label(best_case)), .images = {},
                          .low = -M, .high = M, .scale = graphics::SheetScale::Signed};
  graphics::SheetRow pix{.label = "mean drop per pixel", .note = "", .images = {}, .low = -M, .high = M, .scale = graphics::SheetScale::Signed};
  std::size_t positive = 0;
  for (std::size_t i = 0; i < N; ++i) {
    graphics::SheetImage im{H, W, C, std::vector<double>(input.begin() + static_cast<std::ptrdiff_t>(i * H * W * C), input.begin() + static_cast<std::ptrdiff_t>((i + 1) * H * W * C)), label(i)};
    in_row.images.push_back(std::move(im));
    graphics::SheetImage g{tops.size(), lefts.size(), 1, std::vector<double>(tops.size() * lefts.size(), 0.0), label(i)};
    for (std::size_t p = 0; p < P; ++p) {
      const auto r = static_cast<std::size_t>(std::lower_bound(tops.begin(), tops.end(), rect[4 * p]) - tops.begin());
      const auto c = static_cast<std::size_t>(std::lower_bound(lefts.begin(), lefts.end(), rect[4 * p + 1]) - lefts.begin());
      g.values[r * lefts.size() + c] = drops[p * N + i];
    }
    grid.images.push_back(std::move(g));
    graphics::SheetImage m{H, W, 1, std::vector<double>(means.begin() + static_cast<std::ptrdiff_t>(i * H * W), means.begin() + static_cast<std::ptrdiff_t>((i + 1) * H * W)), label(i)};
    for (double v : m.values) positive += v > 0;
    pix.images.push_back(std::move(m));
  }
  pix.note = std::format("{:.1f}% of pixels positive", 100.0 * static_cast<double>(positive) / static_cast<double>(N * H * W));
  return graphics::image_sheet({in_row, grid, pix}, {.title = title, .columns = N, .tile = 1.0, .max_side = 32, .label_width = 3.0});
}

} // namespace datamunge::nn
