/// @file membership_plots.cpp
/// @brief Shaded membership scatter and stacked membership bars.

#include <datamunge/stats/membership_plots.hpp>

#include <datamunge/plot/heatmap.hpp>
#include <datamunge/plot/palette.hpp>

#include <algorithm>
#include <cmath>
#include <format>
#include <numeric>
#include <stdexcept>

namespace datamunge::stats {

namespace {
void check_row(const std::vector<double>& u) {
  if (u.empty()) throw std::invalid_argument("membership: empty row");
  double s = 0;
  for (double v : u) {
    if (!(v >= 0)) throw std::invalid_argument("membership: values must be nonnegative");
    s += v;
  }
  if (std::abs(s - 1) > 1e-6) throw std::invalid_argument("membership: each row must sum to one");
}
std::size_t argmax(const std::vector<double>& u) { return static_cast<std::size_t>(std::ranges::max_element(u) - u.begin()); }
} // namespace

graphics::RGBA membership_color(const std::vector<double>& u) {
  check_row(u);
  const auto pal = graphics::class_palette();
  double r = 0, g = 0, b = 0;
  for (std::size_t k = 0; k < u.size(); ++k) {
    const auto c = pal[k % pal.size()];
    r += u[k] * c.r, g += u[k] * c.g, b += u[k] * c.b;
  }
  return graphics::RGBA{static_cast<unsigned char>(std::lround(r)), static_cast<unsigned char>(std::lround(g)), static_cast<unsigned char>(std::lround(b))};
}

graphics::RPlot plot_membership_points(const std::vector<double>& x, const std::vector<double>& y, const std::vector<std::vector<double>>& U,
                                       const std::vector<double>& cx, const std::vector<double>& cy, double crisp, const std::string& x_label,
                                       const std::string& y_label) {
  if (y.size() != x.size() || U.size() != x.size()) throw std::invalid_argument("plot_membership_points: x, y and membership must match");
  if (cx.size() != cy.size()) throw std::invalid_argument("plot_membership_points: centre coordinates must match");
  auto plot = graphics::RPlot::create();
  std::vector<double> rx, ry;
  for (std::size_t i = 0; i < x.size(); ++i)
    if (*std::ranges::max_element((check_row(U[i]), U[i])) < crisp) rx.push_back(x[i]), ry.push_back(y[i]);
  if (!rx.empty()) plot.points(rx, ry, std::format("largest membership < {}", graphics::format_value(crisp, 3)), graphics::RGBA{17, 24, 39}, 8.0);
  for (std::size_t i = 0; i < x.size(); ++i) plot.points({x[i]}, {y[i]}, membership_color(U[i]), 5.0);
  // Legend swatches for the pure cluster colours.
  const std::size_t c = U.empty() ? 0 : U.front().size();
  const auto pal = graphics::class_palette();
  std::vector<std::string> names;
  std::vector<graphics::RGBA> cols;
  for (std::size_t k = 0; k < c; ++k) names.push_back(std::format("cluster {}", k + 1)), cols.push_back(pal[k % pal.size()]);
  if (!cx.empty()) {
    plot.points(cx, cy, "centres", graphics::RGBA{234, 88, 12}, 11.0);
    names.push_back("centres"), cols.push_back({234, 88, 12});
  }
  if (!rx.empty()) names.push_back(std::format("largest membership < {}", graphics::format_value(crisp, 3))), cols.push_back({17, 24, 39});
  plot.legend(names, cols);
  // Headroom above the data for the legend, which is drawn at the top right.
  if (!x.empty()) {
    const auto [ylo, yhi] = std::ranges::minmax(y);
    const double span = yhi > ylo ? yhi - ylo : 1.0;
    plot.y_limits(ylo - 0.05 * span, yhi + (0.12 + 0.07 * static_cast<double>(names.size())) * span);
  }
  plot.title("Fuzzy memberships")
      .subtitle(std::format("{} points; {} with largest membership below {}", x.size(), rx.size(), graphics::format_value(crisp, 3)))
      .x_label(x_label).y_label(y_label);
  return plot;
}

graphics::RPlot plot_membership_bars(const std::vector<std::vector<double>>& U) {
  if (U.empty()) throw std::invalid_argument("plot_membership_bars: no rows");
  const std::size_t c = U.front().size();
  for (const auto& u : U) {
    if (u.size() != c) throw std::invalid_argument("plot_membership_bars: rows must have equal length");
    check_row(u);
  }
  std::vector<std::size_t> order(U.size());
  std::iota(order.begin(), order.end(), 0);
  std::ranges::stable_sort(order, [&](std::size_t a, std::size_t b) {
    const auto ka = argmax(U[a]), kb = argmax(U[b]);
    if (ka != kb) return ka < kb;
    return U[a][ka] > U[b][kb];
  });
  std::vector<double> pos(U.size());
  std::iota(pos.begin(), pos.end(), 0.0);
  std::vector<std::vector<double>> values(c, std::vector<double>(U.size()));
  for (std::size_t q = 0; q < order.size(); ++q)
    for (std::size_t k = 0; k < c; ++k) values[k][q] = U[order[q]][k];
  const auto pal = graphics::class_palette();
  std::vector<std::string> labels;
  std::vector<graphics::RGBA> cols;
  for (std::size_t k = 0; k < c; ++k) labels.push_back(std::format("cluster {}", k + 1)), cols.push_back(pal[k % pal.size()]);
  auto plot = graphics::RPlot::create();
  plot.stacked_bars(pos, values, labels, cols, 1.0);
  std::vector<double> sum(c, 0.0), cnt(c, 0.0);
  for (const auto& u : U) {
    const auto k = argmax(u);
    sum[k] += u[k], cnt[k] += 1;
  }
  std::string means;
  for (std::size_t k = 0; k < c; ++k)
    if (cnt[k] > 0) means += (means.empty() ? "" : ", ") + graphics::format_value(sum[k] / cnt[k], 3);
  plot.x_limits(-0.5, static_cast<double>(U.size()) - 0.5).y_limits(0, 1).title("Membership by observation")
      .subtitle(std::format("mean largest membership by cluster: {}", means))
      .x_label("observations, grouped by hard cluster").y_label("membership");
  return plot;
}

} // namespace datamunge::stats
