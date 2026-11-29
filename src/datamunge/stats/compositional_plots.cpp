/// @file compositional_plots.cpp
/// @brief Ternary diagrams, clr biplots and balance dendrograms.

#include <datamunge/stats/compositional_plots.hpp>

#include "model_plot_helpers.hpp"

#include <datamunge/linalg/eigen.hpp>
#include <datamunge/plot/heatmap.hpp>
#include <datamunge/plot/palette.hpp>
#include <datamunge/random/distributions.hpp>
#include <datamunge/stats/compositional.hpp>
#include <datamunge/stats/glm_plots.hpp>

#include <algorithm>
#include <cmath>
#include <format>
#include <functional>
#include <stdexcept>

namespace datamunge::stats {

using graphics::RGBA;
using graphics::RPlot;
using linalg::DenseMatrix;
using namespace plot_detail;

namespace {

void require_positive(const DenseMatrix<double>& x, const char* who) {
  for (std::size_t i = 0; i < x.rows(); ++i)
    for (std::size_t j = 0; j < x.cols(); ++j)
      if (!(x(i, j) > 0) || !std::isfinite(x(i, j)))
        throw std::invalid_argument(std::string(who) + ": compositions must be finite and strictly positive");
}

/// Row indices per group level (one level, "", when groups is empty).
std::vector<std::pair<std::string, std::vector<std::size_t>>> group_rows(const std::vector<std::string>& groups,
                                                                          std::size_t n, const char* who) {
  if (!groups.empty() && groups.size() != n) throw std::invalid_argument(std::string(who) + ": one group per row");
  std::vector<std::pair<std::string, std::vector<std::size_t>>> out;
  if (groups.empty()) {
    std::vector<std::size_t> all(n);
    for (std::size_t i = 0; i < n; ++i) all[i] = i;
    out.emplace_back("", std::move(all));
    return out;
  }
  for (const auto& level : sorted_levels(groups)) {
    std::vector<std::size_t> rows;
    for (std::size_t i = 0; i < n; ++i)
      if (groups[i] == level) rows.push_back(i);
    out.emplace_back(level, std::move(rows));
  }
  return out;
}

RGBA alpha(RGBA c, double a) {
  c.alpha = a;
  return c;
}

double quantile(std::vector<double> v, double p) {
  std::ranges::sort(v);
  const double h = (v.size() - 1) * p;
  const auto lo = static_cast<std::size_t>(std::floor(h));
  const auto hi = std::min(lo + 1, v.size() - 1);
  return v[lo] + (h - lo) * (v[hi] - v[lo]);
}

} // namespace

RPlot plot_ternary(const DenseMatrix<double>& x, const std::array<std::string, 3>& parts,
                   const std::vector<std::string>& groups, double level) {
  if (x.cols() != 3) throw std::invalid_argument("plot_ternary: x must have three columns");
  if (!(level > 0 && level < 1)) throw std::invalid_argument("plot_ternary: level must be in (0, 1)");
  require_positive(x, "plot_ternary");
  const auto sets = group_rows(groups, x.rows(), "plot_ternary");
  auto plot = ternary_frame(parts);
  const auto basis = ilr_basis(3);
  const auto to_xy = [&](double z1, double z2) {
    const auto c = ilr_inverse(DenseMatrix<double>(1, 2, {z1, z2}), basis);
    return ternary_xy(c(0, 0), c(0, 1), c(0, 2));
  };
  for (std::size_t g = 0; g < sets.size(); ++g) {
    const auto& [name, rows] = sets[g];
    const auto color = sets.size() == 1 ? kBlue : graphics::class_color(g);
    DenseMatrix<double> sub(rows.size(), 3);
    std::vector<double> px, py;
    for (std::size_t r = 0; r < rows.size(); ++r) {
      for (std::size_t j = 0; j < 3; ++j) sub(r, j) = x(rows[r], j);
      const auto xy = ternary_xy(sub(r, 0), sub(r, 1), sub(r, 2));
      px.push_back(xy[0]), py.push_back(xy[1]);
    }
    plot.points(px, py, name, alpha(color, 0.55), 4.0);
    const auto z = ilr(sub, basis);
    const double n = static_cast<double>(rows.size());
    double m1 = 0, m2 = 0;
    for (std::size_t r = 0; r < rows.size(); ++r) m1 += z(r, 0) / n, m2 += z(r, 1) / n;
    if (rows.size() >= 4) {
      double s11 = 0, s12 = 0, s22 = 0;
      for (std::size_t r = 0; r < rows.size(); ++r) {
        const double a = z(r, 0) - m1, b = z(r, 1) - m2;
        s11 += a * a / (n - 1), s12 += a * b / (n - 1), s22 += b * b / (n - 1);
      }
      const double f = random::f_quantile(level, 2.0, n - 2);
      const double centre_r = std::sqrt(2 * (n - 1) / (n * (n - 2)) * f);
      const double predict_r = std::sqrt(2 * (n - 1) * (n + 1) / (n * (n - 2)) * f);
      for (const auto& [r, width, a] : {std::tuple{predict_r, 1.0, 0.45}, std::tuple{centre_r, 2.0, 1.0}}) {
        const auto [ex, ey] = ellipse_points(m1, m2, s11, s12, s22, r);
        std::vector<double> tx, ty;
        for (std::size_t k = 0; k < ex.size(); ++k) {
          const auto xy = to_xy(ex[k], ey[k]);
          tx.push_back(xy[0]), ty.push_back(xy[1]);
        }
        plot.lines(tx, ty, alpha(color, a), width);
      }
    }
    const auto c = to_xy(m1, m2);
    plot.points({c[0]}, {c[1]}, color, 9.0);
  }
  plot.title("Ternary diagram")
      .subtitle(std::format("large markers: centres; heavy lines: {0}% region for the centre; light: {0}% prediction region",
                            graphics::format_value(100 * level, 3)));
  return plot;
}

RPlot plot_clr_biplot(const DenseMatrix<double>& x, const std::vector<std::string>& parts,
                      const std::vector<std::string>& groups) {
  const std::size_t n = x.rows(), d = x.cols();
  if (d < 3 || n < 3) throw std::invalid_argument("plot_clr_biplot: need at least three parts and three rows");
  if (parts.size() != d) throw std::invalid_argument("plot_clr_biplot: one name per part");
  require_positive(x, "plot_clr_biplot");
  const auto sets = group_rows(groups, n, "plot_clr_biplot");
  auto z = clr(x);
  for (std::size_t j = 0; j < d; ++j) {
    double m = 0;
    for (std::size_t i = 0; i < n; ++i) m += z(i, j) / n;
    for (std::size_t i = 0; i < n; ++i) z(i, j) -= m;
  }
  DenseMatrix<double> cov(d, d, 0.0);
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < d; ++j)
      for (std::size_t k = 0; k < d; ++k) cov(j, k) += z(i, j) * z(i, k) / (n - 1);
  const auto eig = linalg::symmetric_eigen(cov);
  double total = 0;
  for (double e : eig.eigenvalues) total += std::max(e, 0.0);
  if (!(eig.eigenvalues[1] > 1e-14 * std::max(total, 1.0)))
    throw std::invalid_argument("plot_clr_biplot: the compositions vary in fewer than two directions");
  const double l1 = eig.eigenvalues[0], l2 = eig.eigenvalues[1];
  std::vector<double> s1(n), s2(n);
  double score_max = 0;
  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = 0; j < d; ++j) s1[i] += z(i, j) * eig.eigenvectors(j, 0), s2[i] += z(i, j) * eig.eigenvectors(j, 1);
    s1[i] /= std::sqrt(l1), s2[i] /= std::sqrt(l2);
    score_max = std::max(score_max, std::hypot(s1[i], s2[i]));
  }
  std::vector<double> rx(d), ry(d);
  double ray_max = 0;
  for (std::size_t j = 0; j < d; ++j) {
    rx[j] = eig.eigenvectors(j, 0) * std::sqrt(l1), ry[j] = eig.eigenvectors(j, 1) * std::sqrt(l2);
    ray_max = std::max(ray_max, std::hypot(rx[j], ry[j]));
  }
  const double stretch = ray_max > 0 ? 0.9 * score_max / ray_max : 1.0;
  auto plot = RPlot::create();
  plot.abline_h(0, kLight, 1.0).abline_v(0, kLight, 1.0);
  for (std::size_t g = 0; g < sets.size(); ++g) {
    std::vector<double> px, py;
    for (auto i : sets[g].second) px.push_back(s1[i]), py.push_back(s2[i]);
    plot.points(px, py, sets[g].first, alpha(sets.size() == 1 ? kBlue : graphics::class_color(g), 0.6), 4.5).marker(graphics::class_marker(g));
  }
  std::vector<double> zero(d, 0.0), dx(d), dy(d), lx(d), ly(d);
  double extent = score_max;
  for (std::size_t j = 0; j < d; ++j) {
    dx[j] = stretch * rx[j], dy[j] = stretch * ry[j];
    lx[j] = 1.1 * dx[j], ly[j] = 1.1 * dy[j];
    extent = std::max(extent, 1.2 * std::hypot(dx[j], dy[j]));
  }
  plot.arrows(zero, zero, dx, dy, 0.08, kInk, 1.6);
  spread_labels(lx, ly, 0.22 * extent, 0.07 * extent);
  for (std::size_t j = 0; j < d; ++j) plot.text(lx[j], ly[j], parts[j], kInk, 12);
  plot.x_limits(-1.1 * extent, 1.1 * extent).y_limits(-1.1 * extent, 1.1 * extent).aspect(1.0);
  plot.title("clr biplot")
      .subtitle(std::format("covariance biplot; rays × {}; links between ray tips ≈ SD of log-ratios",
                            graphics::format_value(stretch, 3)))
      .x_label(std::format("clr PC1 ({:.1f}%)", 100 * l1 / total))
      .y_label(std::format("clr PC2 ({:.1f}%)", 100 * l2 / total))
      .size(640, 600);
  return plot;
}

RPlot plot_balance_dendrogram(const DenseMatrix<double>& x, const DenseMatrix<double>& partition,
                              const std::vector<std::string>& parts, const std::vector<std::string>& groups) {
  const std::size_t n = x.rows(), d = x.cols();
  if (d < 2 || partition.rows() != d || partition.cols() != d - 1)
    throw std::invalid_argument("plot_balance_dendrogram: partition must be D x (D - 1)");
  if (parts.size() != d) throw std::invalid_argument("plot_balance_dendrogram: one name per part");
  if (n < 2) throw std::invalid_argument("plot_balance_dendrogram: need at least two rows");
  require_positive(x, "plot_balance_dendrogram");
  const auto sets = group_rows(groups, n, "plot_balance_dendrogram");
  const auto b = ilr(x, balance_basis(partition));  // also validates the signs
  const std::size_t m = d - 1;
  // Each balance's numerator and denominator sets; the tree links a side to the balance with that support.
  std::vector<std::vector<std::size_t>> plus(m), minus(m), support(m);
  for (std::size_t k = 0; k < m; ++k)
    for (std::size_t j = 0; j < d; ++j) {
      if (partition(j, k) > 0) plus[k].push_back(j);
      if (partition(j, k) < 0) minus[k].push_back(j);
      if (partition(j, k) != 0) support[k].push_back(j);
    }
  const auto find_node = [&](const std::vector<std::size_t>& set) -> std::ptrdiff_t {
    for (std::size_t k = 0; k < m; ++k)
      if (support[k] == set) return static_cast<std::ptrdiff_t>(k);
    return -1;
  };
  std::vector<std::size_t> everything(d);
  for (std::size_t j = 0; j < d; ++j) everything[j] = j;
  const auto root = find_node(everything);
  if (root < 0) throw std::invalid_argument("plot_balance_dendrogram: no balance uses every part");
  // Child of a side: a leaf (part index, encoded as -1 - j) or a balance.
  const auto child_of = [&](const std::vector<std::size_t>& side) -> std::ptrdiff_t {
    if (side.size() == 1) return -1 - static_cast<std::ptrdiff_t>(side[0]);
    const auto k = find_node(side);
    if (k < 0) throw std::invalid_argument("plot_balance_dendrogram: not a sequential binary partition");
    return k;
  };
  // Lift each node line above its children's tops by a fixed share of the total variance.
  double gap = 0;
  for (std::size_t k = 0; k < d - 1; ++k) {
    double mean = 0, var = 0;
    for (std::size_t i = 0; i < n; ++i) mean += b(i, k) / n;
    for (std::size_t i = 0; i < n; ++i) var += (b(i, k) - mean) * (b(i, k) - mean) / (n - 1);
    gap += 0.06 * var;
  }
  std::vector<double> leaf_x(d, -1), centre(m), top(m), height(m), variance(m), left_x(m), right_x(m);
  std::vector<std::size_t> order;
  std::vector<bool> seen(m, false);
  std::size_t next_leaf = 0;
  // Returns (x position, top) of the subtree; fills node geometry in post-order.
  std::function<std::pair<double, double>(std::ptrdiff_t)> place = [&](std::ptrdiff_t node) -> std::pair<double, double> {
    if (node < 0) {
      const auto j = static_cast<std::size_t>(-1 - node);
      leaf_x[j] = static_cast<double>(next_leaf++);
      return {leaf_x[j], 0.0};
    }
    const auto k = static_cast<std::size_t>(node);
    if (seen[k]) throw std::invalid_argument("plot_balance_dendrogram: not a sequential binary partition");
    seen[k] = true;
    const auto [lx, lt] = place(child_of(minus[k]));
    const auto [rx, rt] = place(child_of(plus[k]));
    double mean = 0;
    for (std::size_t i = 0; i < n; ++i) mean += b(i, k) / n;
    for (std::size_t i = 0; i < n; ++i) variance[k] += (b(i, k) - mean) * (b(i, k) - mean) / (n - 1);
    left_x[k] = lx, right_x[k] = rx, centre[k] = 0.5 * (lx + rx);
    height[k] = std::max(lt, rt) + gap, top[k] = height[k] + variance[k];
    order.push_back(k);
    return {centre[k], top[k]};
  };
  place(root);
  if (order.size() != m) throw std::invalid_argument("plot_balance_dendrogram: not a sequential binary partition");
  // A common balance scale that fits the narrowest node.
  double half = 1e300, reach = 0;
  for (std::size_t k = 0; k < m; ++k) {
    half = std::min(half, 0.5 * (right_x[k] - left_x[k]));
    std::vector<double> col(n);
    for (std::size_t i = 0; i < n; ++i) col[i] = b(i, k);
    reach = std::max({reach, std::abs(quantile(col, 0.25)), std::abs(quantile(col, 0.75))});
    for (const auto& [name, rows] : sets) {
      double g = 0;
      for (auto i : rows) g += b(i, k) / rows.size();
      reach = std::max(reach, std::abs(g));
    }
  }
  const double scale = reach > 0 ? 0.9 * half / reach : 1.0;
  auto plot = RPlot::create();
  const double ymax = top[static_cast<std::size_t>(root)];
  const double tick = 0.025 * ymax;
  for (std::size_t k = 0; k < m; ++k) {
    // Connectors from each child's top up to this node's line.
    const auto connect = [&](const std::vector<std::size_t>& side, double cx) {
      const double from = side.size() == 1 ? 0.0 : top[static_cast<std::size_t>(find_node(side))];
      plot.segments({cx}, {from}, {cx}, {height[k]}, kGrey, 1.2);
    };
    connect(minus[k], left_x[k]), connect(plus[k], right_x[k]);
    plot.segments({left_x[k]}, {height[k]}, {right_x[k]}, {height[k]}, kGrey, 1.2);
    std::vector<double> col(n);
    for (std::size_t i = 0; i < n; ++i) col[i] = b(i, k);
    const double q1 = quantile(col, 0.25), q2 = quantile(col, 0.5), q3 = quantile(col, 0.75);
    plot.segments({centre[k] + scale * q1}, {height[k]}, {centre[k] + scale * q3}, {height[k]}, alpha(kGrey, 0.45), 9.0);
    plot.segments({centre[k] + scale * q2}, {height[k] - tick}, {centre[k] + scale * q2}, {height[k] + tick}, kInk, 2.0);
    plot.segments({centre[k]}, {height[k]}, {centre[k]}, {top[k]}, kBlue, 5.0);
  }
  for (std::size_t g = 0; g < sets.size(); ++g) {
    std::vector<double> px, py;
    for (std::size_t k = 0; k < m; ++k) {
      double mean = 0;
      for (auto i : sets[g].second) mean += b(i, k) / sets[g].second.size();
      px.push_back(centre[k] + scale * mean), py.push_back(height[k]);
    }
    plot.points(px, py, sets[g].first, sets.size() == 1 ? kInk : graphics::class_color(g), 7.0).marker(graphics::class_marker(g));
  }
  plot.x_ticks(leaf_x, parts).x_limits(-0.6, static_cast<double>(d) - 0.4).y_limits(0, 1.12 * ymax);
  plot.title("Balance dendrogram")
      .subtitle(std::format("bars: balance variance (total {:.3f}); grey: quartiles; tick: median; dots: means",
                            [&] {
                              double t = 0;
                              for (double v : variance) t += v;
                              return t;
                            }()))
      .x_label("").y_label("Variance (bar length)").size(720, 480);
  return plot;
}

} // namespace datamunge::stats
