/// @file som_plots.cpp
/// @brief SOM U-matrix, component planes and hit counts.

#include <datamunge/algorithms/som_plots.hpp>

#include <datamunge/plot/heatmap.hpp>

#include <algorithm>
#include <cmath>
#include <format>
#include <map>
#include <stdexcept>

namespace datamunge::algorithms {

namespace {
void check(const SelfOrganizingMap& s) {
  if (s.rows == 0 || s.cols == 0 || s.weights.size() != s.rows * s.cols) throw std::invalid_argument("som plots: codebook size disagrees with the grid");
  for (const auto& w : s.weights)
    if (w.size() != s.dim) throw std::invalid_argument("som plots: codebook vector of the wrong dimension");
}
std::vector<std::string> indices(std::size_t n) {
  std::vector<std::string> v;
  for (std::size_t i = 0; i < n; ++i) v.push_back(std::to_string(i));
  return v;
}
} // namespace

std::vector<std::vector<double>> som_u_matrix(const SelfOrganizingMap& s) {
  check(s);
  if (s.rows * s.cols < 2) throw std::invalid_argument("som_u_matrix: need at least two units");
  std::vector<std::vector<double>> u(s.rows, std::vector<double>(s.cols, 0.0));
  const auto dist = [&](std::size_t a, std::size_t b) {
    double d = 0;
    for (std::size_t k = 0; k < s.dim; ++k) d += (s.weights[a][k] - s.weights[b][k]) * (s.weights[a][k] - s.weights[b][k]);
    return std::sqrt(d);
  };
  for (std::size_t r = 0; r < s.rows; ++r)
    for (std::size_t c = 0; c < s.cols; ++c) {
      double sum = 0;
      int n = 0;
      const auto add = [&](std::size_t rr, std::size_t cc) { sum += dist(r * s.cols + c, rr * s.cols + cc), ++n; };
      if (r > 0) add(r - 1, c);
      if (r + 1 < s.rows) add(r + 1, c);
      if (c > 0) add(r, c - 1);
      if (c + 1 < s.cols) add(r, c + 1);
      u[r][c] = sum / n;
    }
  return u;
}

std::vector<std::vector<std::size_t>> som_hit_counts(const SelfOrganizingMap& s, const std::vector<std::vector<double>>& data) {
  check(s);
  std::vector<std::vector<std::size_t>> h(s.rows, std::vector<std::size_t>(s.cols, 0));
  for (const auto& x : data) {
    const auto [r, c] = som_bmu(s, x);
    ++h[r][c];
  }
  return h;
}

graphics::RPlot plot_som_u_matrix(const SelfOrganizingMap& s) {
  const auto u = som_u_matrix(s);
  std::vector<double> all;
  for (const auto& row : u) all.insert(all.end(), row.begin(), row.end());
  std::ranges::sort(all);
  const std::size_t n = all.size();
  const double med = n % 2 ? all[n / 2] : 0.5 * (all[n / 2 - 1] + all[n / 2]);
  auto p = graphics::heatmap(u, {.row_labels = indices(s.rows), .col_labels = indices(s.cols), .scale = graphics::ColorScale::sequential(all.front(), all.back()), .color_bar_label = "distance"});
  p.title("U-matrix")
      .subtitle(std::format("mean neighbour distance {} to {}; median {}", graphics::format_value(all.front(), 3), graphics::format_value(all.back(), 3),
                            graphics::format_value(med, 3)))
      .x_label("map column").y_label("map row");
  return p;
}

graphics::RLayout plot_som_component_planes(const SelfOrganizingMap& s, const std::vector<std::string>& names, std::size_t columns) {
  check(s);
  if (!names.empty() && names.size() != s.dim) throw std::invalid_argument("plot_som_component_planes: one name per dimension");
  const std::size_t cols = columns == 0 ? s.dim : std::min(columns, s.dim);
  auto layout = graphics::RLayout::create((s.dim + cols - 1) / cols, cols);
  for (std::size_t k = 0; k < s.dim; ++k) {
    std::vector<std::vector<double>> z(s.rows, std::vector<double>(s.cols));
    double lo = 1e300, hi = -1e300;
    for (std::size_t r = 0; r < s.rows; ++r)
      for (std::size_t c = 0; c < s.cols; ++c) z[r][c] = s.weights[r * s.cols + c][k], lo = std::min(lo, z[r][c]), hi = std::max(hi, z[r][c]);
    auto p = graphics::heatmap(z, {.row_labels = indices(s.rows), .col_labels = indices(s.cols), .scale = graphics::ColorScale::sequential(lo, hi == lo ? lo + 1 : hi)});
    p.title(names.empty() ? std::format("x{}", k + 1) : names[k])
        .subtitle(std::format("{} to {}", graphics::format_value(lo, 3), graphics::format_value(hi, 3)))
        .x_label("map column").y_label("map row");
    layout.add(p);
  }
  return layout;
}

graphics::RPlot plot_som_hits(const SelfOrganizingMap& s, const std::vector<std::vector<double>>& data, const std::vector<int>& labels) {
  check(s);
  if (!labels.empty() && labels.size() != data.size()) throw std::invalid_argument("plot_som_hits: one label per input");
  std::vector<std::vector<double>> z(s.rows, std::vector<double>(s.cols, 0.0));
  std::vector<std::map<int, std::size_t>> classes(s.rows * s.cols);
  std::vector<std::size_t> unit(data.size());
  for (std::size_t i = 0; i < data.size(); ++i) {
    const auto [r, c] = som_bmu(s, data[i]);
    z[r][c] += 1, unit[i] = r * s.cols + c;
    if (!labels.empty()) ++classes[unit[i]][labels[i]];
  }
  std::size_t used = 0, most = 0;
  std::vector<std::vector<std::string>> text(s.rows, std::vector<std::string>(s.cols));
  std::vector<int> major(s.rows * s.cols, 0);
  for (std::size_t r = 0; r < s.rows; ++r)
    for (std::size_t c = 0; c < s.cols; ++c) {
      const auto h = static_cast<std::size_t>(z[r][c]);
      used += h > 0, most = std::max(most, h);
      if (h == 0) continue;
      text[r][c] = std::to_string(h);
      if (!labels.empty()) {
        const auto& m = classes[r * s.cols + c];
        major[r * s.cols + c] = std::ranges::max_element(m, {}, [](const auto& kv) { return kv.second; })->first;
        text[r][c] += std::format(" (c{})", major[r * s.cols + c]);
      }
    }
  auto p = graphics::heatmap(z, {.row_labels = indices(s.rows), .col_labels = indices(s.cols), .scale = graphics::ColorScale::sequential(0.0, std::max<double>(1.0, static_cast<double>(most))), .cell_text = text,
                                  .color_bar_label = "hits"});
  std::string sub = std::format("{} inputs on {} of {} units ({} empty); most hits {}", data.size(), used, s.rows * s.cols, s.rows * s.cols - used, most);
  if (!labels.empty() && !data.empty()) {
    std::size_t agree = 0;
    for (std::size_t i = 0; i < data.size(); ++i) agree += major[unit[i]] == labels[i];
    sub += std::format("; purity {}%", graphics::format_value(100.0 * static_cast<double>(agree) / static_cast<double>(data.size()), 3));
  }
  p.title("Hit counts").subtitle(sub).x_label("map column").y_label("map row");
  return p;
}

} // namespace datamunge::algorithms
