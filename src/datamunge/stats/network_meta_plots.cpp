/// @file network_meta_plots.cpp
/// @brief Network graph, league heatmap and cumulative ranking curves.

#include <datamunge/stats/network_meta_plots.hpp>

#include "model_plot_helpers.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <format>
#include <map>
#include <numbers>
#include <stdexcept>

namespace datamunge::stats {

using graphics::RGBA;
using graphics::RPlot;
using namespace plot_detail;

namespace {

std::vector<std::string> default_names(const std::vector<std::string>& names, std::size_t t, const char* who) {
  if (names.empty()) {
    std::vector<std::string> out;
    for (std::size_t i = 0; i < t; ++i) out.push_back(std::format("T{}", i + 1));
    return out;
  }
  if (names.size() != t) throw std::invalid_argument(std::format("{}: one name per treatment", who));
  return names;
}

const std::array<RGBA, 8> kPalette{RGBA{37, 99, 235}, RGBA{220, 38, 38}, RGBA{22, 163, 74}, RGBA{217, 119, 6},
                                   RGBA{124, 58, 237}, RGBA{8, 145, 178}, RGBA{219, 39, 119}, RGBA{75, 85, 99}};

} // namespace

RPlot plot_network(const std::vector<NetworkStudy>& studies, const std::vector<std::string>& names) {
  if (studies.empty()) throw std::invalid_argument("plot_network: no studies");
  std::size_t t = names.size();
  for (const auto& s : studies)
    for (auto i : s.treatments) {
      if (!names.empty() && i >= names.size()) throw std::invalid_argument("plot_network: treatment index without a name");
      t = std::max(t, i + 1);
    }
  const auto nm = default_names(names, t, "plot_network");
  std::map<std::pair<std::size_t, std::size_t>, int> edges;
  std::vector<int> per(t, 0);
  for (const auto& s : studies) {
    for (auto i : s.treatments) ++per[i];
    for (std::size_t a = 0; a < s.treatments.size(); ++a)
      for (std::size_t b = a + 1; b < s.treatments.size(); ++b)
        ++edges[{std::min(s.treatments[a], s.treatments[b]), std::max(s.treatments[a], s.treatments[b])}];
  }
  std::vector<double> x(t), y(t);
  for (std::size_t i = 0; i < t; ++i) {
    const double a = std::numbers::pi / 2 + 2 * std::numbers::pi * static_cast<double>(i) / static_cast<double>(t);
    x[i] = std::cos(a), y[i] = std::sin(a);
  }
  int emax = 1, nmax = 1;
  for (const auto& [e, c] : edges) emax = std::max(emax, c);
  for (int c : per) nmax = std::max(nmax, c);
  auto p = RPlot::create();
  for (const auto& [e, c] : edges) {
    const auto [i, j] = e;
    p.segments({x[i]}, {y[i]}, {x[j]}, {y[j]}, RGBA{100, 116, 139, 0.7}, 1.5 + 10.0 * c / emax);
  }
  for (const auto& [e, c] : edges) {
    const auto [i, j] = e;
    // Count label beside the edge, offset perpendicular to the edge so that crossing edges
    // keep their labels apart.
    const double dx = x[j] - x[i], dy = y[j] - y[i], len = std::hypot(dx, dy);
    // 42% along the edge rather than at the midpoint, so that diameters do not share a label spot.
    const double mx = x[i] + 0.42 * dx - 0.13 * dy / len, my = y[i] + 0.42 * dy + 0.13 * dx / len - 0.03;
    p.text(mx, my, std::format("{}", c), kInk, 12);
  }
  for (std::size_t i = 0; i < t; ++i) {
    p.points({x[i]}, {y[i]}, kBlue, 8 + 14 * std::sqrt(static_cast<double>(per[i]) / nmax));
    // Name outside the node: beyond it radially, further for nodes at the sides.
    p.text(x[i] * (1 + 0.55 * std::abs(x[i])) , y[i] * 1.27 - 0.03, std::format("{} ({})", nm[i], per[i]), kInk, 12);
  }
  p.title("Treatment network")
      .subtitle(std::format("{} treatments, {} studies, {} direct comparisons", t, studies.size(), edges.size()))
      .x_label("")
      .y_label("")
      .x_limits(-2.0, 2.0)
      .y_limits(-1.45, 1.45)
      .hide_axes()
      .show_grid(false);
  return p;
}

RPlot plot_league(const NetworkEstimates& estimates, const std::vector<std::string>& names, bool ratio_scale,
                  bool larger_is_better) {
  const std::size_t t = estimates.estimate.rows();
  const auto nm = default_names(names, t, "plot_league");
  std::vector<std::size_t> order(t);
  for (std::size_t i = 0; i < t; ++i) order[i] = i;
  if (estimates.p_scores.size() == t)
    std::ranges::stable_sort(order, [&](std::size_t a, std::size_t b) { return estimates.p_scores[a] > estimates.p_scores[b]; });
  double emax = 1e-12;
  for (std::size_t i = 0; i < t; ++i)
    for (std::size_t j = 0; j < t; ++j) emax = std::max(emax, std::abs(estimates.estimate(i, j)));
  const auto show = [&](double v) { return ratio_scale ? std::exp(v) : v; };
  auto p = RPlot::create();
  const double n = static_cast<double>(t);
  for (std::size_t r = 0; r < t; ++r)
    for (std::size_t c = 0; c < t; ++c) {
      const std::size_t i = order[r], j = order[c];
      const double x0 = static_cast<double>(c), y0 = n - 1 - static_cast<double>(r);
      if (i == j) {
        p.polygon({x0, x0 + 1, x0 + 1, x0}, {y0, y0, y0 + 1, y0 + 1}, RGBA{241, 245, 249}, true);
        p.text(x0 + 0.5, y0 + 0.45, nm[i], kInk, 12);
        continue;
      }
      const double e = estimates.estimate(i, j);
      const bool sig = estimates.lower(i, j) > 0 || estimates.upper(i, j) < 0;
      const bool favours_row = larger_is_better ? e > 0 : e < 0;
      const double s = std::min(1.0, std::abs(e) / emax) * (sig ? 0.85 : 0.35);
      const RGBA base = favours_row ? kBlue : kRed;
      const RGBA fill{static_cast<std::uint8_t>(255 + s * (base.r - 255.0)), static_cast<std::uint8_t>(255 + s * (base.g - 255.0)),
                      static_cast<std::uint8_t>(255 + s * (base.b - 255.0))};
      p.polygon({x0, x0 + 1, x0 + 1, x0}, {y0, y0, y0 + 1, y0 + 1}, fill, true);
      const RGBA ink = s > 0.55 ? RGBA{255, 255, 255} : kInk;
      p.text(x0 + 0.5, y0 + 0.58, std::format("{:.2f}", show(e)), ink, 13);
      p.text(x0 + 0.5, y0 + 0.3, std::format("[{:.2f}, {:.2f}]", show(estimates.lower(i, j)), show(estimates.upper(i, j))), ink, 10);
    }
  p.title("League table")
      .subtitle(std::format("row vs column{}; blue favours row, red column; pale: CI includes {}",
                            ratio_scale ? " ratio" : "", ratio_scale ? "1" : "0"))
      .x_label("")
      .y_label("")
      .x_limits(0, n)
      .y_limits(0, n)
      .hide_axes()
      .show_grid(false);
  return p;
}

RPlot plot_network_ranking(const NetworkRanking& ranking, const std::vector<std::string>& names) {
  const std::size_t t = ranking.cumulative.rows();
  const auto nm = default_names(names, t, "plot_network_ranking");
  std::vector<std::size_t> order(t);
  for (std::size_t i = 0; i < t; ++i) order[i] = i;
  std::ranges::stable_sort(order, [&](std::size_t a, std::size_t b) { return ranking.sucra[a] > ranking.sucra[b]; });
  auto p = RPlot::create();
  std::vector<double> rx;
  for (std::size_t r = 0; r < t; ++r) rx.push_back(static_cast<double>(r + 1));
  for (std::size_t k = 0; k < t; ++k) {
    const std::size_t i = order[k];
    std::vector<double> cy;
    for (std::size_t r = 0; r < t; ++r) cy.push_back(ranking.cumulative(i, r));
    const RGBA c = kPalette[k % kPalette.size()];
    p.lines(rx, cy, std::format("{} (SUCRA {:.2f})", nm[i], ranking.sucra[i]), c, 2.2).points(rx, cy, c, 4.5);
  }
  std::vector<std::string> lab;
  for (std::size_t r = 0; r < t; ++r) lab.push_back(std::format("{}", r + 1));
  p.x_ticks(rx, lab);
  p.title("Cumulative ranking")
      .subtitle(std::format("probability of being among the best r; {} draws", ranking.draws))
      .x_label("Rank r")
      .y_label("Cumulative probability")
      .x_limits(0.8, static_cast<double>(t) + 0.2)
      .y_limits(0, 1.45);
  return p;
}

} // namespace datamunge::stats
