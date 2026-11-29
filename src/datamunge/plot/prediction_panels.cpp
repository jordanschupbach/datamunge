/// @file prediction_panels.cpp
/// @brief Top-k prediction panels.

#include <datamunge/plot/prediction_panels.hpp>

#include <datamunge/plot/heatmap.hpp>

#include <algorithm>
#include <cmath>
#include <format>
#include <numeric>
#include <stdexcept>

namespace datamunge::graphics {

std::vector<std::vector<double>> class_probabilities(const std::vector<std::vector<double>>& logits) {
  if (logits.empty()) throw std::invalid_argument("class_probabilities: no rows");
  std::vector<std::vector<double>> out;
  for (const auto& row : logits) {
    if (row.empty() || row.size() != logits[0].size()) throw std::invalid_argument("class_probabilities: rows must be nonempty and equal length");
    for (double v : row)
      if (!std::isfinite(v)) throw std::invalid_argument("class_probabilities: scores must be finite");
    const double m = *std::max_element(row.begin(), row.end());
    std::vector<double> p(row.size());
    double s = 0;
    for (std::size_t c = 0; c < row.size(); ++c) s += p[c] = std::exp(row[c] - m);
    for (auto& v : p) v /= s;
    out.push_back(std::move(p));
  }
  return out;
}

std::vector<std::size_t> top_k_classes(const std::vector<double>& p, std::size_t k) {
  std::vector<std::size_t> idx(p.size());
  std::iota(idx.begin(), idx.end(), 0);
  std::stable_sort(idx.begin(), idx.end(), [&](std::size_t a, std::size_t b) { return p[a] > p[b]; });
  idx.resize(std::min(k, p.size()));
  return idx;
}

namespace {
void check(const std::vector<std::vector<double>>& p, const std::vector<int>& labels) {
  if (p.empty() || p.size() != labels.size()) throw std::invalid_argument("top-k predictions: one label per probability row");
  for (std::size_t i = 0; i < p.size(); ++i)
    if (p[i].size() != p[0].size() || p[0].empty() || labels[i] < 0 || static_cast<std::size_t>(labels[i]) >= p[i].size())
      throw std::invalid_argument("top-k predictions: ragged rows or label out of range");
}
} // namespace

std::vector<std::size_t> select_predictions(const std::vector<std::vector<double>>& p, const std::vector<int>& labels, std::size_t count,
                                            PredictionSelection sel) {
  check(p, labels);
  std::vector<std::size_t> idx;
  std::vector<double> top(p.size());
  for (std::size_t i = 0; i < p.size(); ++i) {
    const auto t = top_k_classes(p[i], 1)[0];
    top[i] = p[i][t];
    if (sel != PredictionSelection::MostConfused || t != static_cast<std::size_t>(labels[i])) idx.push_back(i);
  }
  if (sel == PredictionSelection::MostConfused)
    std::stable_sort(idx.begin(), idx.end(), [&](std::size_t a, std::size_t b) { return top[a] > top[b]; });
  else if (sel == PredictionSelection::LeastConfident)
    std::stable_sort(idx.begin(), idx.end(), [&](std::size_t a, std::size_t b) { return top[a] < top[b]; });
  idx.resize(std::min(count, idx.size()));
  return idx;
}

Diagram plot_top_k_predictions(const std::vector<SheetImage>& images, const std::vector<std::vector<double>>& p, const std::vector<int>& labels,
                               const TopKPanelOptions& o) {
  check(p, labels);
  if (images.size() != p.size()) throw std::invalid_argument("plot_top_k_predictions: one image per example");
  if (o.k == 0 || o.columns == 0 || !(o.high > o.low)) throw std::invalid_argument("plot_top_k_predictions: k and columns must be positive, high > low");
  const std::size_t C = p[0].size(), k = std::min(o.k, C);
  if (!o.class_names.empty() && o.class_names.size() != C) throw std::invalid_argument("plot_top_k_predictions: one name per class");
  const auto name = [&](std::size_t c) { return o.class_names.empty() ? std::to_string(c) : o.class_names[c]; };
  std::size_t top1 = 0, topk = 0;
  for (std::size_t i = 0; i < p.size(); ++i) {
    const auto t = top_k_classes(p[i], k);
    top1 += t[0] == static_cast<std::size_t>(labels[i]);
    topk += std::find(t.begin(), t.end(), static_cast<std::size_t>(labels[i])) != t.end();
  }
  const auto chosen = select_predictions(p, labels, o.count, o.select);
  // Layout (units): tile T, then a name column and a bar column, per example.
  const double T = 1.25, name_w = 1.25, bar_w = 1.5, value_w = 0.6, cell_w = T + 0.15 + name_w + bar_w + value_w + 0.35;
  const double row_h = std::max(T, 0.34 * static_cast<double>(k)) + 0.55;
  Diagram d(64, 1500);
  const std::size_t cols = std::min(o.columns, std::max<std::size_t>(chosen.size(), 1));
  const double width = static_cast<double>(cols) * cell_w;
  double y = 0;
  if (!o.title.empty()) d.label({width / 2, y + 0.45}, o.title, 20);
  const double N = static_cast<double>(p.size());
  d.label({width / 2, y}, std::format("top-1 {}%, top-{} {}% of {}", format_value(100.0 * double(top1) / N, 1), k,
                                      format_value(100.0 * double(topk) / N, 1), p.size()), 12, RGB{100, 116, 139});
  y -= 0.45;
  const RGB green{22, 163, 74}, red{220, 38, 38}, grey{148, 163, 184};
  for (std::size_t q = 0; q < chosen.size(); ++q) {
    const std::size_t i = chosen[q];
    const double left = static_cast<double>(q % cols) * cell_w, top = y - static_cast<double>(q / cols) * row_h;
    const auto im = pool_image(images[i], o.max_side);
    std::vector<RGB> cells;
    for (std::size_t r = 0; r < im.height; ++r)
      for (std::size_t c = 0; c < im.width; ++c) {
        const double* v = &im.values[(r * im.width + c) * im.channels];
        // 32 levels per channel keep the SVG small.
        const auto b = [&](double x) { return static_cast<int>(std::lround(255.0 * std::round(31.0 * std::clamp((x - o.low) / (o.high - o.low), 0.0, 1.0)) / 31.0)); };
        cells.push_back(im.channels == 3 ? RGB{b(v[0]), b(v[1]), b(v[2])} : RGB{b(v[0]), b(v[0]), b(v[0])});
      }
    d.raster({left, top}, T / double(im.width), T / double(im.height), im.width, std::move(cells));
    d.path({{left, top}, {left + T, top}, {left + T, top - T}, {left, top - T}, {left, top}}, DiagramStroke{RGB{148, 163, 184}, 0.6});
    const auto t = top_k_classes(p[i], k);
    const bool wrong = t[0] != static_cast<std::size_t>(labels[i]);
    d.label({left + T / 2, top - T - 0.22}, std::format("{}{}", name(labels[i]), wrong ? " (missed)" : ""), 11, wrong ? RGB{185, 28, 28} : RGB{51, 65, 85});
    for (std::size_t r = 0; r < k; ++r) {
      const double cy = top - 0.2 - 0.34 * static_cast<double>(r), bx = left + T + 0.15 + name_w;
      const std::size_t c = t[r];
      const RGB fill = c == static_cast<std::size_t>(labels[i]) ? green : (r == 0 ? red : grey);
      d.label({left + T + 0.15 + name_w / 2, cy}, name(c), 11, RGB{51, 65, 85});
      d.polygon({{bx, cy + 0.11}, {bx + bar_w, cy + 0.11}, {bx + bar_w, cy - 0.11}, {bx, cy - 0.11}}, RGB{241, 245, 249},
                DiagramStroke{RGB{203, 213, 225}, 0.6});
      // A minimum width keeps a near-zero bar's colour (e.g. the true class) visible.
      const double w = std::max(0.04, bar_w * p[i][c]);
      d.polygon({{bx, cy + 0.11}, {bx + w, cy + 0.11}, {bx + w, cy - 0.11}, {bx, cy - 0.11}}, fill, DiagramStroke{fill, 0.5});
      d.label({bx + bar_w + value_w / 2 + 0.05, cy}, format_value(p[i][c], 2), 10, RGB{71, 85, 105});
    }
  }
  return d;
}

} // namespace datamunge::graphics
