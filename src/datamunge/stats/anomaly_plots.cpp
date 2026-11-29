/// @file anomaly_plots.cpp
/// @brief Anomaly scores over the data and their distribution.

#include <datamunge/stats/anomaly_plots.hpp>

#include <datamunge/plot/heatmap.hpp>

#include <algorithm>
#include <cmath>
#include <format>
#include <stdexcept>

namespace datamunge::stats {

graphics::RLayout plot_anomaly_scores(const std::vector<double>& s, double thr, const AnomalyPlotOptions& o) {
  const std::size_t n = s.size();
  if (n == 0) throw std::invalid_argument("plot_anomaly_scores: no scores");
  if ((!o.labels.empty() && o.labels.size() != n) || (!o.x.empty() && o.x.size() != n))
    throw std::invalid_argument("plot_anomaly_scores: labels and x need one entry per score");
  if (o.bins == 0) throw std::invalid_argument("plot_anomaly_scores: bins must be positive");
  if (!std::isfinite(thr)) throw std::invalid_argument("plot_anomaly_scores: threshold must be finite");
  for (double v : s)
    if (!std::isfinite(v)) throw std::invalid_argument("plot_anomaly_scores: scores must be finite");
  const bool lab = !o.labels.empty();
  std::vector<double> x(o.x);
  if (x.empty())
    for (std::size_t i = 0; i < n; ++i) x.push_back(static_cast<double>(i));
  const auto [x0, x1] = std::ranges::minmax(x);
  const auto [s0, s1] = std::ranges::minmax(s);
  double lo = std::min(s0, thr), hi = std::max(s1, thr);
  const double span = hi - lo > 0 ? hi - lo : 1.0;
  std::vector<double> fx, fy, ax, ay;
  std::size_t flagged = 0, tp = 0, pos = 0, normal = 0, fp = 0;
  for (std::size_t i = 0; i < n; ++i) {
    const bool f = s[i] > thr, a = lab && o.labels[i] != 0;
    flagged += f, pos += a, normal += lab && !a, tp += f && a, fp += f && lab && !a;
    if (f) fx.push_back(x[i]), fy.push_back(s[i]);
    if (a) ax.push_back(x[i]), ay.push_back(s[i]);
  }
  auto left = graphics::RPlot::create();
  left.lines(x, s, graphics::RGBA{148, 163, 184}, 1.0);
  // Known anomalies as larger dark dots underneath, so they show as a dark ring.
  if (lab && !ax.empty()) left.points(ax, ay, "known anomaly", graphics::RGBA{17, 24, 39}, 7.0);
  left.points(x, s, "score", graphics::RGBA{100, 116, 139}, 3.0);
  if (!fx.empty()) left.points(fx, fy, "flagged", graphics::RGBA{220, 38, 38}, 4.0);
  left.lines({x0, x1}, {thr, thr}, "threshold", graphics::RGBA{126, 34, 206}, 1.8);
  left.y_limits(lo - 0.05 * span, hi + 0.35 * span);
  std::string sub = std::format("{} of {} above the threshold {}", flagged, n, graphics::format_value(thr, 4));
  if (lab)
    sub += std::format("; precision {}, recall {}", flagged ? graphics::format_value(static_cast<double>(tp) / static_cast<double>(flagged), 3) : std::string("n/a"),
                       pos ? graphics::format_value(static_cast<double>(tp) / static_cast<double>(pos), 3) : std::string("n/a"));
  left.title(o.title).subtitle(sub).x_label(o.x_label).y_label(o.score_label);

  // Shared bins over [lo, hi]; each group's bars are densities.
  const double w = span / static_cast<double>(o.bins);
  const auto hist = [&](bool anomalous) {
    std::vector<double> c(o.bins, 0.0);
    std::size_t total = 0;
    for (std::size_t i = 0; i < n; ++i) {
      if (lab && (o.labels[i] != 0) != anomalous) continue;
      auto b = static_cast<std::size_t>(std::floor((s[i] - lo) / w));
      ++c[std::min(b, o.bins - 1)], ++total;
    }
    for (double& v : c) v = total ? v / (static_cast<double>(total) * w) : 0.0;
    return c;
  };
  std::vector<double> centres(o.bins);
  for (std::size_t b = 0; b < o.bins; ++b) centres[b] = lo + (static_cast<double>(b) + 0.5) * w;
  auto right = graphics::RPlot::create();
  double top = 0;
  const auto h0 = hist(false);
  top = std::max(top, *std::ranges::max_element(h0));
  right.bars(centres, h0, lab ? "normal" : "all cases", graphics::RGBA{100, 116, 139, 0.75}, w);
  if (lab && pos) {
    const auto h1 = hist(true);
    top = std::max(top, *std::ranges::max_element(h1));
    right.bars(centres, h1, "known anomaly", graphics::RGBA{220, 38, 38, 0.55}, w);
  }
  right.lines({thr, thr}, {0.0, top * 1.05}, "threshold", graphics::RGBA{126, 34, 206}, 1.8);
  right.y_limits(0.0, top * 1.4);
  const auto pct = [](std::size_t a, std::size_t b) { return b ? std::format("{:.1f}%", 100.0 * static_cast<double>(a) / static_cast<double>(b)) : std::string("n/a"); };
  right.title("Score distribution")
      .subtitle(lab ? std::format("above the threshold: {} of normal, {} of anomalous cases", pct(fp, normal), pct(tp, pos))
                    : std::format("threshold at the {} point of the scores", pct(n - flagged, n)))
      .x_label(o.score_label).y_label("density");
  return graphics::RLayout::create(1, 2).add(left).add(right);
}

} // namespace datamunge::stats
