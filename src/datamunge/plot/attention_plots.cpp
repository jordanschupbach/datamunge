/// @file attention_plots.cpp
/// @brief Attention heatmaps and patch maps: C++ wrapper over attention_plots.h (the panels are
///        built in C; the RLayout is assembled here).

#include <datamunge/plot/attention_plots.hpp>

#include <datamunge/plot/attention_plots.h>

#include "detail/builder.hpp"

#include <deque>

namespace datamunge::graphics {

double attention_entropy(const std::vector<double>& w, std::size_t keys) {
  double out = 0;
  base::check(datamunge_plot_attention_entropy(w.data(), w.size(), keys, &out));
  return out;
}

RLayout plot_attention_heads(const std::vector<AttentionHead>& heads, std::size_t Q, std::size_t K, const AttentionHeadsOptions& o) {
  std::vector<datamunge_plot_AttentionHead> c;
  c.reserve(heads.size());
  for (const auto& h : heads) c.push_back({base::text(h.title), h.weights.data(), h.weights.size()});
  const detail::TextArray ql(o.query_labels), kl(o.key_labels);
  const datamunge_plot_AttentionHeadsOptions co{ql.data(), ql.size(), kl.data(), kl.size(), o.columns};
  std::vector<RPlot> plots(heads.size());
  std::deque<detail::Builder> builders;
  std::vector<datamunge_plot_PlotBuilder> panels;
  panels.reserve(plots.size());
  for (auto& p : plots) panels.push_back(*builders.emplace_back(p).c());
  std::size_t rows = 0, cols = 0;
  base::check(datamunge_plot_attention_heads(c.data(), c.size(), Q, K, &co, panels.data(), &rows, &cols));
  auto layout = RLayout::create(rows, cols);
  for (const auto& p : plots) layout.add(p);
  return layout;
}

std::vector<double> expand_patch_map(const std::vector<double>& v, std::size_t gr, std::size_t gc, std::size_t H, std::size_t W) {
  double* out = nullptr;
  base::check(datamunge_plot_expand_patch_map(v.data(), v.size(), gr, gc, H, W, &out));
  base::CBuffer<double> owned(out);
  return std::vector<double>(out, out + H * W);
}

} // namespace datamunge::graphics
