/// @file classifier_figures.cpp
/// @brief Network logits into the Stage 1 classifier figures.

#include <datamunge/nn/classifier_figures.hpp>

#include <datamunge/plot/heatmap.hpp>
#include <datamunge/stats/classifier_plots.hpp>

#include <algorithm>
#include <cmath>
#include <format>
#include <numeric>
#include <stdexcept>

namespace datamunge::nn {

namespace {
struct Rows {
  std::size_t n, c;
  std::vector<double> z;
  std::vector<int> y;
};
Rows read(const Tensor& logits, const Tensor& labels) {
  if (logits.dim() != 2 || labels.dim() != 1 || logits.size(0) != labels.size(0) || logits.size(0) == 0 || logits.size(1) == 0)
    throw std::invalid_argument("network classifier figures: need [N, C] logits and [N] labels");
  Rows r{static_cast<std::size_t>(logits.size(0)), static_cast<std::size_t>(logits.size(1)), logits.to_vector<double>(), labels.to_vector<int>()};
  for (int v : r.y)
    if (v < 0 || static_cast<std::size_t>(v) >= r.c) throw std::invalid_argument("network classifier figures: label out of range");
  for (double v : r.z)
    if (!std::isfinite(v)) throw std::invalid_argument("network classifier figures: logits must be finite");
  return r;
}
} // namespace

TopLabelConfidence top_label_confidence(const Tensor& logits, const Tensor& labels) {
  const auto r = read(logits, labels);
  TopLabelConfidence out;
  for (std::size_t i = 0; i < r.n; ++i) {
    const double* row = r.z.data() + i * r.c;
    const auto top = static_cast<std::size_t>(std::max_element(row, row + r.c) - row);
    double s = 0;
    for (std::size_t k = 0; k < r.c; ++k) s += std::exp(row[k] - row[top]);
    out.confidence.push_back(1.0 / s);
    out.correct.push_back(top == static_cast<std::size_t>(r.y[i]) ? 1 : 0);
  }
  return out;
}

graphics::RPlot plot_network_calibration(const Tensor& logits, const Tensor& labels, const std::string& name, std::size_t bins) {
  const auto t = top_label_confidence(logits, labels);
  const double acc = std::accumulate(t.correct.begin(), t.correct.end(), 0.0) / double(t.correct.size());
  const double mc = std::accumulate(t.confidence.begin(), t.confidence.end(), 0.0) / double(t.confidence.size());
  auto p = stats::plot_calibration(t.correct, {t.confidence}, {name}, bins);
  p.subtitle(std::format("{}: accuracy {}%, mean confidence {}", name, graphics::format_value(100 * acc, 1), graphics::format_value(mc, 3)))
      .x_label("top-label confidence").y_label("accuracy (share correct)");
  return p;
}

graphics::RPlot plot_network_confusion(const Tensor& logits, const Tensor& labels, const std::vector<std::string>& names, bool normalize) {
  const auto r = read(logits, labels);
  if (!names.empty() && names.size() != r.c) throw std::invalid_argument("plot_network_confusion: one name per class");
  const auto name = [&](std::size_t k) { return names.empty() ? std::to_string(k) : names[k]; };
  std::vector<std::string> truth, predicted, order;
  for (std::size_t k = 0; k < r.c; ++k) order.push_back(name(k));
  for (std::size_t i = 0; i < r.n; ++i) {
    const double* row = r.z.data() + i * r.c;
    truth.push_back(name(static_cast<std::size_t>(r.y[i])));
    predicted.push_back(name(static_cast<std::size_t>(std::max_element(row, row + r.c) - row)));
  }
  return stats::plot_confusion_matrix(truth, predicted, normalize, order);
}

} // namespace datamunge::nn
