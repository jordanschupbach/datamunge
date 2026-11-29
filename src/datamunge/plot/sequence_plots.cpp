/// @file sequence_plots.cpp
/// @brief Sequence-model diagnostics.

#include <datamunge/plot/sequence_plots.hpp>

#include <datamunge/plot/heatmap.hpp>

#include <algorithm>
#include <cmath>
#include <format>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace datamunge::graphics {

std::vector<double> token_losses(const std::vector<std::vector<double>>& logits, const std::vector<int>& targets) {
  if (logits.size() != targets.size()) throw std::invalid_argument("token_losses: one target per position");
  std::vector<double> out;
  for (std::size_t t = 0; t < logits.size(); ++t) {
    const auto& row = logits[t];
    if (row.empty() || targets[t] < 0 || static_cast<std::size_t>(targets[t]) >= row.size()) throw std::invalid_argument("token_losses: target out of range");
    double m = -std::numeric_limits<double>::infinity();
    for (double v : row) {
      if (!std::isfinite(v)) throw std::invalid_argument("token_losses: scores must be finite");
      m = std::max(m, v);
    }
    double s = 0;
    for (double v : row) s += std::exp(v - m);
    out.push_back(m + std::log(s) - row[static_cast<std::size_t>(targets[t])]);
  }
  return out;
}

Diagram plot_token_comparison(const std::vector<TokenSequences>& ex, const std::string& title) {
  if (ex.empty()) throw std::invalid_argument("plot_token_comparison: no examples");
  std::size_t longest = 1, right_all = 0, total = 0, exact = 0;
  for (const auto& e : ex) {
    if (e.target.empty()) throw std::invalid_argument("plot_token_comparison: empty target");
    longest = std::max({longest, e.input.size(), e.target.size(), e.predicted.size()});
  }
  double cw = 0.5;
  for (const auto& e : ex)
    for (const auto* seq : {&e.input, &e.target, &e.predicted})
      for (const auto& tok : *seq) cw = std::max(cw, Diagram::measure_text(tok, 12) / 64.0 + 0.2);
  const double label_w = 2.0, lh = 0.36, block = 3 * lh + 0.35;
  Diagram d(64, 1300);
  const double width = label_w + static_cast<double>(longest) * (cw + 0.06);
  if (!title.empty()) d.label({width / 2, 0.55}, title, 20);
  const RGB green{22, 163, 74}, red{220, 38, 38}, grey{148, 163, 184}, ink{51, 65, 85};
  double top = -0.25;
  for (const auto& e : ex) {
    std::size_t right = 0;
    for (std::size_t t = 0; t < e.target.size(); ++t) right += t < e.predicted.size() && e.predicted[t] == e.target[t];
    const bool same = right == e.target.size() && e.predicted.size() == e.target.size();
    right_all += right, total += e.target.size(), exact += same;
    const std::vector<std::pair<std::string, const std::vector<std::string>*>> lines{{"input", &e.input}, {"target", &e.target}, {"predicted", &e.predicted}};
    for (std::size_t l = 0; l < 3; ++l) {
      const double cy = top - static_cast<double>(l) * lh;
      d.label({0.6, cy}, lines[l].first, 10, RGB{100, 116, 139});
      for (std::size_t t = 0; t < lines[l].second->size(); ++t) {
        const double cx = label_w + static_cast<double>(t) * (cw + 0.06) + cw / 2;
        RGB edge = grey, fill{248, 250, 252}, text = ink;
        if (l == 2) {
          const bool ok = t < e.target.size() && (*lines[l].second)[t] == e.target[t];
          edge = text = ok ? green : red;
          fill = ok ? RGB{220, 252, 231} : RGB{254, 226, 226};
        }
        d.polygon({{cx - cw / 2, cy + 0.15}, {cx + cw / 2, cy + 0.15}, {cx + cw / 2, cy - 0.15}, {cx - cw / 2, cy - 0.15}}, fill,
                  DiagramStroke{edge, l == 2 ? 1.4 : 0.7});
        d.text({cx, cy}, (*lines[l].second)[t], 12, text);  // text(), unlike label(), draws no white box
      }
    }
    d.label({1.45, top - lh}, e.label, 11);
    d.label({1.45, top - 2 * lh}, std::format("{}/{} right", right, e.target.size()), 10, same ? green : red);
    top -= block;
  }
  d.label({width / 2, 0.15},
          std::format("tokens right {}%, exact {}% ({} examples)", format_value(100.0 * double(right_all) / double(total), 1),
                      format_value(100.0 * double(exact) / double(ex.size()), 1), ex.size()),
          12, RGB{100, 116, 139});
  return d;
}

double alignment_on_expected(const std::vector<std::vector<double>>& w, const std::vector<int>& expected) {
  if (w.size() != expected.size()) throw std::invalid_argument("alignment_on_expected: one expectation per output position");
  double s = 0;
  std::size_t n = 0;
  for (std::size_t t = 0; t < w.size(); ++t) {
    if (expected[t] < 0) continue;
    if (static_cast<std::size_t>(expected[t]) >= w[t].size()) throw std::invalid_argument("alignment_on_expected: expected index out of range");
    s += w[t][static_cast<std::size_t>(expected[t])], ++n;
  }
  return n ? s / double(n) : std::numeric_limits<double>::quiet_NaN();
}

RLayout plot_alignment_and_loss(const std::vector<std::vector<double>>& w, const std::vector<std::string>& in, const std::vector<std::string>& out,
                                const std::vector<double>& losses, const std::vector<bool>& correct, const std::vector<int>& expected,
                                const std::string& title) {
  const std::size_t To = out.size(), Ti = in.size();
  if (To == 0 || Ti == 0 || w.size() != To || losses.size() != To || correct.size() != To || (!expected.empty() && expected.size() != To))
    throw std::invalid_argument("plot_alignment_and_loss: sizes must match the target and input tokens");
  double peak = 0;
  for (const auto& row : w) {
    if (row.size() != Ti) throw std::invalid_argument("plot_alignment_and_loss: weights must be outputs × inputs");
    for (double v : row) peak = std::max(peak, v);
  }
  // Heatmap: x = input position, y = output position with the first output at the top.
  auto left = RPlot::create();
  // White to dark blue, so dark text reads on low weights and white text on high ones.
  const auto scale = ColorScale::sequential(0.0, 1.0, {{248, 250, 252}, {30, 64, 175}});
  for (std::size_t t = 0; t < To; ++t)
    for (std::size_t s = 0; s < Ti; ++s) {
      const double x = double(s), y = double(To - 1 - t);
      const auto c = scale(std::clamp(w[t][s], 0.0, 1.0));
      left.polygon({x - 0.5, x + 0.5, x + 0.5, x - 0.5}, {y - 0.5, y - 0.5, y + 0.5, y + 0.5}, c);
      left.text(x, y, format_value(w[t][s], 2), w[t][s] > 0.5 ? RGBA{255, 255, 255} : RGBA{30, 41, 59}, 10);
    }
  std::string sub;
  if (!expected.empty() && std::any_of(expected.begin(), expected.end(), [](int e) { return e >= 0; })) {
    std::vector<double> ex, ey;
    for (std::size_t t = 0; t < To; ++t)
      if (expected[t] >= 0) {
        const double x = double(expected[t]), y = double(To - 1 - t);
        left.lines({x - 0.45, x + 0.45, x + 0.45, x - 0.45, x - 0.45}, {y - 0.45, y - 0.45, y + 0.45, y + 0.45, y - 0.45}, ex.empty() ? "expected" : "",
                   RGBA{220, 38, 38}, 2.0);
        ex.push_back(x), ey.push_back(y);
      }
    sub = std::format("{:.1f}% of attention on the expected input", 100.0 * alignment_on_expected(w, expected));
  } else {
    sub = std::format("largest weight {}", format_value(peak, 3));
  }
  std::vector<double> xt(Ti), yt(To);
  std::iota(xt.begin(), xt.end(), 0.0);
  std::vector<std::string> ylabels(To);
  for (std::size_t t = 0; t < To; ++t) yt[t] = double(To - 1 - t), ylabels[t] = out[t];
  left.x_ticks(xt, in).y_ticks(yt, ylabels).x_limits(-0.5, double(Ti) - 0.5).y_limits(-0.5, double(To) - 0.5 + 0.9)
      .title("Alignment").subtitle(sub).x_label("input token").y_label("target token (first at top)");
  // Per-token loss.
  auto right = RPlot::create();
  std::vector<double> gx, gy, bx, by;
  std::size_t k = 0;
  for (std::size_t t = 0; t < To; ++t) {
    if (!std::isfinite(losses[t])) throw std::invalid_argument("plot_alignment_and_loss: losses must be finite");
    (correct[t] ? gx : bx).push_back(double(t)), (correct[t] ? gy : by).push_back(losses[t]);
    k += correct[t];
  }
  if (!gx.empty()) right.bars(gx, gy, "arg-max right", RGBA{22, 163, 74}, 0.7);
  if (!bx.empty()) right.bars(bx, by, "arg-max wrong", RGBA{220, 38, 38}, 0.7);
  std::vector<double> ot(To);
  std::iota(ot.begin(), ot.end(), 0.0);
  const double mx = *std::max_element(losses.begin(), losses.end());
  right.x_ticks(ot, out).x_limits(-0.6, double(To) - 0.4).y_limits(0, 1.4 * std::max(mx, 1e-9))
      .title("Loss per target token")
      .subtitle(std::format("{}/{} right; mean loss {} nats", k, To, format_value(std::accumulate(losses.begin(), losses.end(), 0.0) / double(To), 3)))
      .x_label("target token").y_label("cross-entropy (nats)");
  auto layout = RLayout::create(1, 2);
  layout.add(left).add(right);
  if (!title.empty()) layout.title(title);
  return layout;
}

} // namespace datamunge::graphics
