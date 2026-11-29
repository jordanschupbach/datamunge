/// @file reconstruction_plots.cpp
/// @brief Reconstruction sheets.

#include <datamunge/plot/reconstruction_plots.hpp>

#include <datamunge/plot/image_sheet.hpp>

#include <algorithm>
#include <cmath>
#include <format>
#include <numeric>
#include <stdexcept>

namespace datamunge::graphics {

std::vector<double> reconstruction_errors(const std::vector<std::vector<double>>& in, const std::vector<std::vector<double>>& out) {
  if (in.empty() || in.size() != out.size()) throw std::invalid_argument("reconstruction_errors: need one reconstruction per input");
  std::vector<double> e;
  for (std::size_t i = 0; i < in.size(); ++i) {
    if (in[i].empty() || in[i].size() != out[i].size()) throw std::invalid_argument("reconstruction_errors: sizes differ");
    double s = 0;
    for (std::size_t k = 0; k < in[i].size(); ++k) {
      if (!std::isfinite(in[i][k]) || !std::isfinite(out[i][k])) throw std::invalid_argument("reconstruction_errors: values must be finite");
      s += (in[i][k] - out[i][k]) * (in[i][k] - out[i][k]);
    }
    e.push_back(s / static_cast<double>(in[i].size()));
  }
  return e;
}

std::vector<std::size_t> select_reconstructions(const std::vector<double>& e, std::size_t count, ReconstructionSelection sel) {
  std::vector<std::size_t> order(e.size());
  std::iota(order.begin(), order.end(), 0);
  count = std::min(count, e.size());
  if (sel == ReconstructionSelection::First) return {order.begin(), order.begin() + static_cast<std::ptrdiff_t>(count)};
  std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return e[a] < e[b]; });
  if (sel == ReconstructionSelection::Best) return {order.begin(), order.begin() + static_cast<std::ptrdiff_t>(count)};
  std::vector<std::size_t> worst(order.rbegin(), order.rend());
  std::stable_sort(worst.begin(), worst.end(), [&](std::size_t a, std::size_t b) { return e[a] > e[b]; });
  if (sel == ReconstructionSelection::Worst) return {worst.begin(), worst.begin() + static_cast<std::ptrdiff_t>(count)};
  const std::size_t nb = (count + 1) / 2, nw = count / 2;
  std::vector<std::size_t> out(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(nb));
  for (std::size_t i = 0; i < nw; ++i) out.push_back(worst[nw - 1 - i]);  // worst last
  return out;
}

Diagram plot_reconstructions(const std::vector<std::vector<double>>& in, const std::vector<std::vector<double>>& out, std::size_t H, std::size_t W,
                             const ReconstructionOptions& o) {
  const auto e = reconstruction_errors(in, out);
  if (H == 0 || W == 0 || in[0].size() != H * W) throw std::invalid_argument("plot_reconstructions: images must be height × width");
  if (!o.labels.empty() && o.labels.size() != in.size()) throw std::invalid_argument("plot_reconstructions: one label per sample");
  if (!(o.high > o.low)) throw std::invalid_argument("plot_reconstructions: high must exceed low");
  const auto chosen = select_reconstructions(e, o.count, o.select);
  // Rank of each sample by error (1 = best).
  std::vector<std::size_t> order(e.size()), rank(e.size());
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return e[a] < e[b]; });
  for (std::size_t r = 0; r < order.size(); ++r) rank[order[r]] = r + 1;
  double peak = 0;
  for (auto i : chosen)
    for (std::size_t k = 0; k < H * W; ++k) peak = std::max(peak, std::abs(in[i][k] - out[i][k]));
  const double mean = std::accumulate(e.begin(), e.end(), 0.0) / static_cast<double>(e.size());
  SheetRow a{.label = "input", .note = std::format("{} samples; mean MSE {:.4g}", e.size(), mean), .images = {}, .low = o.low, .high = o.high};
  SheetRow b{.label = "reconstruction", .note = "", .images = {}, .low = o.low, .high = o.high};
  SheetRow c{.label = "|difference|", .note = std::format("scale 0 to {:.3g}", peak), .images = {}, .low = 0, .high = peak > 0 ? peak : 1,
             .scale = SheetScale::Heat};
  std::size_t lo = e.size(), hi = 0;
  for (auto i : chosen) {
    const std::string name = o.labels.empty() ? std::to_string(i) : o.labels[i];
    a.images.push_back({H, W, 1, in[i], name});
    b.images.push_back({H, W, 1, out[i], std::format("{:.3g}", e[i])});
    std::vector<double> d(H * W);
    for (std::size_t k = 0; k < H * W; ++k) d[k] = std::abs(in[i][k] - out[i][k]);
    c.images.push_back({H, W, 1, std::move(d), std::format("rank {}", rank[i])});
    lo = std::min(lo, rank[i]), hi = std::max(hi, rank[i]);
  }
  b.note = std::format("captions: MSE; ranks {}–{} of {}", lo, hi, e.size());
  return image_sheet({a, b, c}, {.title = o.title, .columns = chosen.size(), .tile = 0.85, .max_side = 32, .label_width = 2.6});
}

} // namespace datamunge::graphics
