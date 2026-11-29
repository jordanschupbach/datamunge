/// @file attention_plots.cpp
/// @brief Attention heatmaps and patch maps.

#include <datamunge/plot/attention_plots.hpp>

#include <datamunge/plot/heatmap.hpp>

#include <algorithm>
#include <cmath>
#include <format>
#include <stdexcept>

namespace datamunge::graphics {

double attention_entropy(const std::vector<double>& w, std::size_t keys) {
  if (keys == 0 || w.empty() || w.size() % keys != 0) throw std::invalid_argument("attention_entropy: weights must be rows of keys");
  double total = 0;
  std::size_t rows = 0;
  for (std::size_t r = 0; r < w.size() / keys; ++r) {
    double s = 0;
    for (std::size_t k = 0; k < keys; ++k) {
      const double v = w[r * keys + k];
      if (!(v >= 0) || !std::isfinite(v)) throw std::invalid_argument("attention_entropy: weights must be nonnegative and finite");
      s += v;
    }
    if (s == 0) continue;
    double h = 0;
    for (std::size_t k = 0; k < keys; ++k) {
      const double p = w[r * keys + k] / s;
      if (p > 0) h -= p * std::log2(p);
    }
    total += h, ++rows;
  }
  return rows ? total / static_cast<double>(rows) : 0.0;
}

RLayout plot_attention_heads(const std::vector<AttentionHead>& heads, std::size_t Q, std::size_t K, const AttentionHeadsOptions& o) {
  if (heads.empty() || Q == 0 || K == 0) throw std::invalid_argument("plot_attention_heads: need heads, queries and keys");
  if (!o.query_labels.empty() && o.query_labels.size() != Q) throw std::invalid_argument("plot_attention_heads: one label per query");
  if (!o.key_labels.empty() && o.key_labels.size() != K) throw std::invalid_argument("plot_attention_heads: one label per key");
  double top = 0;
  for (const auto& h : heads) {
    if (h.weights.size() != Q * K) throw std::invalid_argument("plot_attention_heads: each head needs queries × keys weights");
    (void)attention_entropy(h.weights, K);  // validates
    top = std::max(top, *std::max_element(h.weights.begin(), h.weights.end()));
  }
  if (top == 0) top = 1;
  const auto labels = [](const std::vector<std::string>& given, std::size_t n) {
    if (!given.empty()) return given;
    std::vector<std::string> out;
    for (std::size_t i = 0; i < n; ++i) out.push_back(std::to_string(i));
    return out;
  };
  const auto rows = labels(o.query_labels, Q), cols = labels(o.key_labels, K);
  const std::size_t per_row = o.columns ? o.columns : heads.size();
  auto layout = RLayout::create((heads.size() + per_row - 1) / per_row, per_row);
  const auto scale = ColorScale::sequential(0.0, top);
  for (std::size_t i = 0; i < heads.size(); ++i) {
    std::vector<std::vector<double>> m(Q, std::vector<double>(K));
    for (std::size_t q = 0; q < Q; ++q)
      for (std::size_t k = 0; k < K; ++k) m[q][k] = heads[i].weights[q * K + k];
    auto p = heatmap(m, {.row_labels = rows, .col_labels = cols, .scale = scale, .color_bar = i + 1 == heads.size(), .color_bar_label = "weight",
                         .cell_border = RGBA{255, 255, 255, 0.0}});
    p.title(heads[i].title)
        .subtitle(std::format("entropy {:.2f} bits; max {}", attention_entropy(heads[i].weights, K),
                              format_value(*std::max_element(heads[i].weights.begin(), heads[i].weights.end()), 3)))
        .x_label("key").y_label("query");
    layout.add(p);
  }
  return layout;
}

std::vector<double> expand_patch_map(const std::vector<double>& v, std::size_t gr, std::size_t gc, std::size_t H, std::size_t W) {
  if (gr == 0 || gc == 0 || v.size() != gr * gc || H % gr != 0 || W % gc != 0 || H == 0 || W == 0)
    throw std::invalid_argument("expand_patch_map: the image sides must be multiples of the patch grid");
  std::vector<double> out(H * W);
  for (std::size_t y = 0; y < H; ++y)
    for (std::size_t x = 0; x < W; ++x) out[y * W + x] = v[(y / (H / gr)) * gc + x / (W / gc)];
  return out;
}

} // namespace datamunge::graphics
