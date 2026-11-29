/// @file multivariate_plots.cpp
/// @brief Figures for PCA and factor analysis.

#include <datamunge/stats/multivariate_plots.hpp>

#include "model_plot_helpers.hpp"

#include <datamunge/linalg/cholesky.hpp>
#include <datamunge/linalg/eigen.hpp>
#include <datamunge/plot/class_regions.hpp>
#include <datamunge/plot/heatmap.hpp>
#include <datamunge/plot/palette.hpp>
#include <datamunge/random/distributions.hpp>
#include <datamunge/stats/hotelling_test.hpp>

#include <algorithm>
#include <array>
#include <limits>
#include <cmath>
#include <format>
#include <numbers>
#include <numeric>
#include <random>
#include <stdexcept>

namespace datamunge::stats {

using graphics::RGBA;
using graphics::RLayout;
using graphics::RPlot;
using linalg::DenseMatrix;
using namespace plot_detail;

namespace {

double median_of(std::vector<double> v) {
  std::ranges::sort(v);
  const std::size_t n = v.size();
  return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

graphics::ColorScale signed_unit_scale() {
  auto colors = graphics::diverging_colors(255);
  std::ranges::reverse(colors);  // blue for positive values
  return graphics::ColorScale::diverging(-1, 1, 0, colors);
}

std::string pc_label(const PCA& pca, std::size_t k) {
  return std::format("PC{} ({:.1f}%)", k + 1, 100 * pca.explained_variance_ratio()[k]);
}

RLayout grid_of(const std::vector<RPlot>& panels, std::size_t width, std::size_t height) {
  const std::size_t cols = grid_cols(panels.size()), rows = (panels.size() + cols - 1) / cols;
  auto layout = RLayout::create(rows, cols);
  for (const auto& p : panels) layout.add(p);
  layout.size(width * cols, height * rows).fit_panels();
  return layout;
}

} // namespace

// ---------------------------------------------------------------- PCA

RPlot plot_biplot(const PCA& pca, const std::vector<std::string>& groups, BiplotScaling scaling,
                  std::size_t cx, std::size_t cy) {
  const auto& t = pca.scores();
  const auto& v = pca.loadings();
  const auto& ev = pca.explained_variance();
  const std::size_t n = t.rows(), p = v.rows();
  if (cx >= v.cols() || cy >= v.cols() || cx == cy) throw std::invalid_argument("plot_biplot: invalid components");
  if (!groups.empty() && groups.size() != n) throw std::invalid_argument("plot_biplot: one group label per kept row");
  const bool corr = scaling == BiplotScaling::correlation;
  const double sx = corr && ev[cx] > 0 ? std::sqrt(ev[cx]) : 1.0, sy = corr && ev[cy] > 0 ? std::sqrt(ev[cy]) : 1.0;
  std::vector<double> x(n), y(n), ax(p), ay(p);
  for (std::size_t i = 0; i < n; ++i) x[i] = t(i, cx) / sx, y[i] = t(i, cy) / sy;
  for (std::size_t j = 0; j < p; ++j) ax[j] = v(j, cx) * sx, ay[j] = v(j, cy) * sy;
  double reach = 0, arrow = 0;
  for (std::size_t i = 0; i < n; ++i) reach = std::max(reach, std::hypot(x[i], y[i]));
  for (std::size_t j = 0; j < p; ++j) arrow = std::max(arrow, std::hypot(ax[j], ay[j]));
  const double stretch = arrow > 0 ? 0.8 * reach / arrow : 1.0;
  auto plot = RPlot::create();
  if (groups.empty()) {
    plot.points(x, y, kPoint, 4.0);
  } else {
    std::vector<std::string> levels;
    for (const auto& g : groups)
      if (std::ranges::find(levels, g) == levels.end()) levels.push_back(g);
    for (std::size_t l = 0; l < levels.size(); ++l) {
      std::vector<double> gx, gy;
      for (std::size_t i = 0; i < n; ++i)
        if (groups[i] == levels[l]) gx.push_back(x[i]), gy.push_back(y[i]);
      auto c = graphics::class_color(l);
      c.alpha = 0.7;
      plot.points(gx, gy, levels[l], c, 4.0);
    }
  }
  std::vector<double> zero(p, 0.0), dx(p), dy(p);
  for (std::size_t j = 0; j < p; ++j) dx[j] = stretch * ax[j], dy[j] = stretch * ay[j];
  plot.arrows(zero, zero, dx, dy, 0.08, kRed, 1.8);
  const double lim = 1.2 * std::max(reach, 1e-12);
  std::vector<double> lx(p), ly(p);
  for (std::size_t j = 0; j < p; ++j) lx[j] = 1.12 * dx[j], ly[j] = 1.12 * dy[j];
  spread_labels(lx, ly, 0.35 * lim, 0.09 * lim);
  for (std::size_t j = 0; j < p; ++j) plot.text(lx[j], ly[j], pca.feature_names()[j], kRed, 12);
  plot.x_limits(-lim, lim).y_limits(-lim, lim).aspect(1.0);
  plot.title("PCA biplot")
      .subtitle(corr ? std::format("correlation scaling: standardized scores; arrows × {}", graphics::format_value(stretch, 3))
                     : std::format("distance scaling: component scores; loadings × {}", graphics::format_value(stretch, 3)))
      .x_label(pc_label(pca, cx)).y_label(pc_label(pca, cy)).size(680, 640);
  return plot;
}

DenseMatrix<double> pca_correlations(const PCA& pca) {
  const auto& v = pca.loadings();
  const auto& ev = pca.explained_variance();
  const std::size_t p = v.rows(), k = v.cols();
  DenseMatrix<double> r(p, k, 0.0);
  for (std::size_t j = 0; j < p; ++j) {
    double var = 0;
    for (std::size_t a = 0; a < k; ++a) var += v(j, a) * v(j, a) * ev[a];
    for (std::size_t a = 0; a < k; ++a) r(j, a) = var > 0 ? v(j, a) * std::sqrt(ev[a]) / std::sqrt(var) : 0.0;
  }
  return r;
}

RLayout plot_pca_loadings(const PCA& pca, std::size_t components) {
  const auto& v = pca.loadings();
  const std::size_t p = v.rows();
  if (components == 0 || components > v.cols()) throw std::invalid_argument("plot_pca_loadings: invalid number of components");
  const auto& names = pca.feature_names();
  std::vector<std::string> rows(names.rbegin(), names.rend());
  std::vector<RPlot> panels;
  for (std::size_t a = 0; a < components; ++a) {
    auto plot = RPlot::create();
    std::vector<double> values;
    std::vector<RGBA> colors;
    for (std::size_t j = p; j-- > 0;) {
      values.push_back(v(j, a));
      colors.push_back(v(j, a) >= 0 ? kBlue : kRed);
    }
    hbars(plot, values, colors);
    label_rows(plot, rows);
    fit_row_labels(plot, rows, true);
    plot.lines({0, 0}, {-0.7, static_cast<double>(p) - 0.3}, kInk, 1.0);
    plot.x_limits(-1, 1).title(std::format("PC{}", a + 1))
        .subtitle(std::format("{:.1f}% of the variance", 100 * pca.explained_variance_ratio()[a]))
        .x_label("Loading").y_label("");
    panels.push_back(std::move(plot));
  }
  std::vector<std::vector<double>> cells(p, std::vector<double>(components));
  std::vector<std::string> cols;
  for (std::size_t a = 0; a < components; ++a) cols.push_back(std::format("PC{}", a + 1));
  for (std::size_t j = 0; j < p; ++j)
    for (std::size_t a = 0; a < components; ++a) cells[j][a] = v(j, a);
  auto heat = RPlot::create();
  graphics::add_heatmap(heat, cells, {.row_labels = names, .col_labels = cols, .scale = signed_unit_scale(),
                                      .show_values = p * components <= 120, .color_bar_label = "loading"});
  heat.title("Loadings").x_label("").y_label("");
  panels.push_back(std::move(heat));
  if (v.cols() >= 2) {
    const auto r = pca_correlations(pca);
    auto circle = RPlot::create();
    std::vector<double> cx, cy, hx, hy;
    for (int k = 0; k <= 120; ++k) {
      const double t = 2 * std::numbers::pi * k / 120.0;
      cx.push_back(std::cos(t)), cy.push_back(std::sin(t)), hx.push_back(0.5 * std::cos(t)), hy.push_back(0.5 * std::sin(t));
    }
    circle.lines(cx, cy, kGrey, 1.2).lines(hx, hy, kLight, 1.0);
    circle.lines({-1, 1}, {0, 0}, kLight, 0.8).lines({0, 0}, {-1, 1}, kLight, 0.8);
    std::vector<double> zero(p, 0.0), dx(p), dy(p);
    for (std::size_t j = 0; j < p; ++j) dx[j] = r(j, 0), dy[j] = r(j, 1);
    circle.arrows(zero, zero, dx, dy, 0.08, kBlue, 1.8);
    std::vector<double> lx(p), ly(p);
    for (std::size_t j = 0; j < p; ++j) {
      const double len = std::max(std::hypot(dx[j], dy[j]), 1e-12);
      lx[j] = dx[j] + 0.14 * dx[j] / len, ly[j] = dy[j] + 0.14 * dy[j] / len;
    }
    spread_labels(lx, ly, 0.45, 0.12);
    for (std::size_t j = 0; j < p; ++j) circle.text(lx[j], ly[j], names[j], kInk, 12);
    circle.x_limits(-1.25, 1.25).y_limits(-1.25, 1.25).aspect(1.0);
    circle.title("Correlation circle").subtitle("correlations with PC1 and PC2; inner circle at 0.5")
        .x_label(pc_label(pca, 0)).y_label(pc_label(pca, 1));
    panels.push_back(std::move(circle));
  }
  return grid_of(panels, 440, std::max<std::size_t>(380, 120 + 28 * p));
}

ExplainedVariance explained_variance(const PCA& pca, std::size_t permutations, double quantile, std::uint64_t seed) {
  if (!(quantile > 0 && quantile < 1)) throw std::invalid_argument("explained_variance: quantile must be in (0, 1)");
  ExplainedVariance e;
  e.eigenvalues = pca.explained_variance();
  e.ratio = pca.explained_variance_ratio();
  e.cumulative = pca.cumulative_explained_variance_ratio();
  e.parallel_quantile = quantile;
  const std::size_t p = e.eigenvalues.size();
  for (std::size_t k = 0; k < p; ++k) {
    double b = 0;
    for (std::size_t i = k; i < p; ++i) b += 1.0 / static_cast<double>(i + 1);
    e.broken_stick.push_back(b / static_cast<double>(p));
  }
  while (e.retained_broken_stick < p && e.ratio[e.retained_broken_stick] > e.broken_stick[e.retained_broken_stick])
    ++e.retained_broken_stick;
  if (permutations == 0) return e;
  // Preprocessed data X = T V' (the basis is complete).
  const auto& t = pca.scores();
  const auto& v = pca.loadings();
  const std::size_t n = t.rows();
  if (n < 2) return e;
  DenseMatrix<double> x(n, p, 0.0);
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < p; ++j)
      for (std::size_t a = 0; a < v.cols(); ++a) x(i, j) += t(i, a) * v(j, a);
  std::mt19937_64 rng(seed);
  std::vector<std::vector<double>> draws(p);
  std::vector<std::size_t> order(n);
  DenseMatrix<double> shuffled(n, p);
  for (std::size_t b = 0; b < permutations; ++b) {
    for (std::size_t j = 0; j < p; ++j) {
      std::iota(order.begin(), order.end(), 0);
      if (j > 0) std::ranges::shuffle(order, rng);
      for (std::size_t i = 0; i < n; ++i) shuffled(i, j) = x(order[i], j);
    }
    DenseMatrix<double> c(p, p, 0.0);
    for (std::size_t i = 0; i < n; ++i)
      for (std::size_t j = 0; j < p; ++j)
        for (std::size_t l = j; l < p; ++l) c(j, l) += shuffled(i, j) * shuffled(i, l) / static_cast<double>(n - 1);
    for (std::size_t j = 0; j < p; ++j)
      for (std::size_t l = 0; l < j; ++l) c(j, l) = c(l, j);
    const auto eig = linalg::symmetric_eigen(c);
    for (std::size_t k = 0; k < p; ++k) draws[k].push_back(eig.eigenvalues[k]);
  }
  for (auto& d : draws) {
    std::ranges::sort(d);
    const double pos = quantile * static_cast<double>(d.size() - 1);
    const auto lo = static_cast<std::size_t>(std::floor(pos));
    const auto hi = std::min(lo + 1, d.size() - 1);
    e.parallel.push_back(d[lo] + (pos - static_cast<double>(lo)) * (d[hi] - d[lo]));
  }
  while (e.retained_parallel < p && e.eigenvalues[e.retained_parallel] > e.parallel[e.retained_parallel]) ++e.retained_parallel;
  return e;
}

RLayout plot_explained_variance(const ExplainedVariance& e) {
  const std::size_t p = e.eigenvalues.size();
  if (p == 0 || e.ratio.size() != p || e.cumulative.size() != p) throw std::invalid_argument("plot_explained_variance: empty");
  std::vector<double> k(p);
  std::iota(k.begin(), k.end(), 1.0);
  const double total = std::accumulate(e.eigenvalues.begin(), e.eigenvalues.end(), 0.0);
  auto eig = RPlot::create();
  eig.bars(k, e.eigenvalues, "eigenvalue", RGBA{96, 165, 250}, 0.7);
  if (e.broken_stick.size() == p) {
    std::vector<double> stick;
    for (double b : e.broken_stick) stick.push_back(b * total);
    eig.line(k, stick, "broken stick", kGrey, 2.0).points(k, stick, kGrey, 4.0);
  }
  std::string sub;
  if (e.parallel.size() == p) {
    eig.line(k, e.parallel, std::format("parallel analysis ({:.0f}%)", 100 * e.parallel_quantile), kRed, 2.0)
        .points(k, e.parallel, kRed, 4.0);
    sub = std::format("parallel analysis keeps {}", e.retained_parallel);
  }
  if (e.broken_stick.size() == p) sub += (sub.empty() ? "" : "; ") + std::format("broken stick keeps {}", e.retained_broken_stick);
  if (p <= 25) {
    std::vector<std::string> labels;
    for (std::size_t i = 0; i < p; ++i) labels.push_back(std::to_string(i + 1));
    eig.x_ticks(k, labels);
  }
  eig.title("Eigenvalues").subtitle(sub).x_label("Component").y_label("Variance");
  auto cum = RPlot::create();
  cum.bars(k, e.ratio, "individual", RGBA{96, 165, 250}, 0.7).line(k, e.cumulative, "cumulative", kBlue, 2.2)
      .points(k, e.cumulative, kBlue, 5.0);
  // Above the first point, below the others (the later bars are short).
  for (std::size_t i = 0; i < p && i < 12; ++i)
    cum.text(k[i], e.cumulative[i] + (i == 0 ? 0.05 : -0.06), std::format("{:.0f}%", 100 * e.cumulative[i]), kInk, 11);
  cum.y_limits(0, 1.12);
  if (p <= 25) {
    std::vector<std::string> labels;
    for (std::size_t i = 0; i < p; ++i) labels.push_back(std::to_string(i + 1));
    cum.x_ticks(k, labels);
  }
  cum.title("Share of variance").x_label("Component").y_label("Proportion");
  auto layout = RLayout::create(1, 2);
  layout.add(eig).add(cum).size(1150, 440).fit_panels();
  return layout;
}

PcaDistances pca_distances(const PCA& pca, std::size_t components, double level) {
  const auto& t = pca.scores();
  const auto& ev = pca.explained_variance();
  if (components == 0 || components >= ev.size()) throw std::invalid_argument("pca_distances: components must be in [1, p)");
  if (!(level > 0 && level < 1)) throw std::invalid_argument("pca_distances: level must be in (0, 1)");
  PcaDistances d;
  d.components = components, d.level = level;
  for (std::size_t i = 0; i < t.rows(); ++i) {
    double s = 0, o = 0;
    for (std::size_t a = 0; a < ev.size(); ++a) {
      if (a < components) s += ev[a] > 0 ? t(i, a) * t(i, a) / ev[a] : 0.0;
      else o += t(i, a) * t(i, a);
    }
    d.score.push_back(std::sqrt(s));
    d.orthogonal.push_back(std::sqrt(o));
  }
  d.score_cutoff = std::sqrt(random::chi_squared_quantile(level, static_cast<double>(components)));
  std::vector<double> z;
  for (double o : d.orthogonal) z.push_back(std::cbrt(o * o));
  const double m = median_of(z);
  std::vector<double> dev;
  for (double v : z) dev.push_back(std::abs(v - m));
  const double s = 1.482602218505602 * median_of(dev);
  d.orthogonal_cutoff = std::pow(std::max(0.0, m + s * random::normal_quantile(level)), 1.5);
  return d;
}

RPlot plot_pca_outliers(const PcaDistances& d, const std::vector<std::string>& labels) {
  const std::size_t n = d.score.size();
  if (d.orthogonal.size() != n || (!labels.empty() && labels.size() != n))
    throw std::invalid_argument("plot_pca_outliers: one distance pair and label per row");
  auto plot = RPlot::create();
  std::vector<double> ix, iy, ox, oy;
  std::size_t beyond = 0;
  for (std::size_t i = 0; i < n; ++i) {
    const bool out = d.score[i] > d.score_cutoff || d.orthogonal[i] > d.orthogonal_cutoff;
    (out ? ox : ix).push_back(d.score[i]);
    (out ? oy : iy).push_back(d.orthogonal[i]);
    beyond += out;
  }
  const double xmax = 1.15 * std::max(n ? std::ranges::max(d.score) : 0.0, d.score_cutoff);
  const double ymax = 1.15 * std::max(n ? std::ranges::max(d.orthogonal) : 0.0, d.orthogonal_cutoff);
  plot.lines({d.score_cutoff, d.score_cutoff}, {0, ymax}, kRed, 1.2).lines({0, xmax}, {d.orthogonal_cutoff, d.orthogonal_cutoff}, kRed, 1.2);
  if (!ix.empty()) plot.points(ix, iy, kPoint, 4.0);
  if (!ox.empty()) plot.points(ox, oy, kRed, 5.0);
  std::vector<double> lx, ly;
  std::vector<std::string> lt;
  for (std::size_t i = 0; i < n; ++i)
    if (d.score[i] > d.score_cutoff || d.orthogonal[i] > d.orthogonal_cutoff) {
      lx.push_back(d.score[i] + 0.03 * xmax), ly.push_back(d.orthogonal[i] + 0.035 * ymax);
      lt.push_back(labels.empty() ? std::to_string(i + 1) : labels[i]);
    }
  spread_labels(lx, ly, 0.05 * xmax, 0.04 * ymax);
  for (std::size_t i = 0; i < lt.size(); ++i) plot.text(lx[i], ly[i], lt[i], kInk, 11);
  plot.text(0.5 * d.score_cutoff, 0.96 * ymax, "orthogonal outliers", kGrey, 11)
      .text(0.5 * (d.score_cutoff + xmax), 0.96 * ymax, "bad leverage", kGrey, 11)
      .text(0.5 * (d.score_cutoff + xmax), d.orthogonal_cutoff - 0.04 * ymax, "good leverage", kGrey, 11);
  plot.x_limits(0, xmax).y_limits(0, ymax);
  plot.title("PCA outlier map")
      .subtitle(std::format("{} component{}; {} of {} rows beyond a {}% cut-off", d.components, d.components == 1 ? "" : "s",
                            beyond, n, graphics::format_value(100 * d.level, 3)))
      .x_label("Score distance").y_label("Orthogonal distance").size(700, 500);
  return plot;
}

// ---------------------------------------------------------------- factor analysis

FactorSolution factor_solution(const FactorAnalysis& fa) {
  const auto& l = fa.loadings();
  const std::size_t p = l.rows(), k = l.cols();
  FactorSolution s;
  s.indicators = fa.feature_names();
  for (std::size_t a = 0; a < k; ++a) s.factors.push_back(std::format("F{}", a + 1));
  s.loadings = DenseMatrix<double>(p, k, 0.0);
  for (std::size_t j = 0; j < p; ++j) {
    const double var = fa.communalities()[j] + fa.uniquenesses()[j];
    const double sd = var > 0 ? std::sqrt(var) : 1.0;
    for (std::size_t a = 0; a < k; ++a) s.loadings(j, a) = l(j, a) / sd;
    s.uniquenesses.push_back(var > 0 ? fa.uniquenesses()[j] / var : 0.0);
  }
  return s;
}

FactorSolution factor_solution(const ObliqueRotation& rotation, const std::vector<std::string>& indicators) {
  const auto& pm = rotation.pattern;
  const auto& phi = rotation.factor_correlation;
  const std::size_t p = pm.rows(), k = pm.cols();
  if (indicators.size() != p) throw std::invalid_argument("factor_solution: one name per pattern row");
  FactorSolution s;
  s.indicators = indicators;
  for (std::size_t a = 0; a < k; ++a) s.factors.push_back(std::format("F{}", a + 1));
  s.loadings = pm;
  s.factor_correlation = phi;
  for (std::size_t j = 0; j < p; ++j) {
    double h = 0;
    for (std::size_t a = 0; a < k; ++a)
      for (std::size_t b = 0; b < k; ++b) h += pm(j, a) * phi(a, b) * pm(j, b);
    s.uniquenesses.push_back(1 - h);
  }
  return s;
}

FactorSolution factor_solution(const CFAFit& fit, const CFASpecification& spec, const std::vector<std::string>& indicators,
                               const std::vector<std::string>& factors) {
  const auto& l = fit.loadings;
  const std::size_t p = l.rows(), k = l.cols();
  if (indicators.size() != p || factors.size() != k || fit.implied_covariance.rows() != p ||
      fit.factor_covariance.rows() != k || fit.residual_covariance.rows() != p)
    throw std::invalid_argument("factor_solution: names and matrices do not match the fit");
  FactorSolution s;
  s.indicators = indicators;
  s.factors = factors;
  s.loadings = DenseMatrix<double>(p, k, 0.0);
  for (std::size_t j = 0; j < p; ++j) {
    const double sd = std::sqrt(fit.implied_covariance(j, j));
    for (std::size_t a = 0; a < k; ++a) s.loadings(j, a) = l(j, a) * std::sqrt(fit.factor_covariance(a, a)) / sd;
    s.uniquenesses.push_back(fit.residual_covariance(j, j) / fit.implied_covariance(j, j));
  }
  if (k > 1) {
    s.factor_correlation = DenseMatrix<double>(k, k, 0.0);
    for (std::size_t a = 0; a < k; ++a)
      for (std::size_t b = 0; b < k; ++b)
        s.factor_correlation(a, b) =
            fit.factor_covariance(a, b) / std::sqrt(fit.factor_covariance(a, a) * fit.factor_covariance(b, b));
  }
  if (spec.loadings.free_entries.rows() == p && spec.loadings.free_entries.cols() == k) s.free = spec.loadings.free_entries;
  return s;
}

graphics::Diagram plot_factor_diagram(const FactorSolution& s, double threshold) {
  const std::size_t p = s.indicators.size(), k = s.factors.size();
  if (p == 0 || k == 0 || s.loadings.rows() != p || s.loadings.cols() != k || s.uniquenesses.size() != p ||
      (s.factor_correlation.rows() != 0 && (s.factor_correlation.rows() != k || s.factor_correlation.cols() != k)))
    throw std::invalid_argument("plot_factor_diagram: inconsistent solution");
  const bool masked = s.free.rows() == p && s.free.cols() == k;
  const auto drawn = [&](std::size_t j, std::size_t a) {
    return masked ? s.free(j, a) != 0 : std::abs(s.loadings(j, a)) >= threshold;
  };
  // Indicators grouped by their main factor, in input order within each group.
  std::vector<std::size_t> main(p), order(p);
  for (std::size_t j = 0; j < p; ++j) {
    std::size_t best = 0;
    for (std::size_t a = 1; a < k; ++a)
      if (std::abs(s.loadings(j, a)) > std::abs(s.loadings(j, best))) best = a;
    main[j] = best;
  }
  std::iota(order.begin(), order.end(), 0);
  std::ranges::stable_sort(order, [&](auto a, auto b) { return main[a] < main[b]; });
  const double gap = 1.8, fy = 4.2;
  std::vector<double> ix(p), fx(k, 0.0);
  std::vector<std::size_t> count(k, 0);
  for (std::size_t r = 0; r < p; ++r) ix[order[r]] = gap * static_cast<double>(r);
  for (std::size_t j = 0; j < p; ++j) fx[main[j]] += ix[j], ++count[main[j]];
  for (std::size_t a = 0; a < k; ++a)
    fx[a] = count[a] ? fx[a] / static_cast<double>(count[a]) : gap * static_cast<double>(p - 1) * (a + 0.5) / static_cast<double>(k);
  // Keep factor circles apart.
  std::vector<std::size_t> forder(k);
  std::iota(forder.begin(), forder.end(), 0);
  std::ranges::stable_sort(forder, [&](auto a, auto b) { return fx[a] < fx[b]; });
  for (std::size_t r = 1; r < k; ++r) fx[forder[r]] = std::max(fx[forder[r]], fx[forder[r - 1]] + 2.2);

  graphics::Diagram d(60, 1100);
  graphics::DiagramNodeStyle latent;
  latent.circle = true;
  latent.width = latent.height = 1.3;
  latent.fill = {224, 239, 252};
  graphics::DiagramNodeStyle box;
  box.width = 1.45, box.height = 0.7, box.font_size = 15;
  for (std::size_t a = 0; a < k; ++a) d.node("f" + std::to_string(a), {fx[a], fy}, s.factors[a], latent);
  for (std::size_t j = 0; j < p; ++j) d.node("x" + std::to_string(j), {ix[j], 0}, s.indicators[j], box);
  const graphics::RGB pos{37, 99, 235}, neg{220, 38, 38};
  for (std::size_t j = 0; j < p; ++j)
    for (std::size_t a = 0; a < k; ++a) {
      if (!drawn(j, a)) continue;
      const double v = s.loadings(j, a);
      graphics::DiagramStroke stroke;
      stroke.arrow = true;
      stroke.color = v >= 0 ? pos : neg;
      stroke.width = 0.8 + 3.0 * std::min(1.0, std::abs(v));
      stroke.dashed = a != main[j];
      d.edge("f" + std::to_string(a), "x" + std::to_string(j), {}, stroke);
      const double t = a == main[j] ? 0.36 : 0.66;  // cross-loading labels nearer their factor
      d.label({ix[j] + t * (fx[a] - ix[j]), 0.35 + t * (fy - 0.65 - 0.35)}, std::format("{:.2f}", v), 13, stroke.color);
    }
  for (std::size_t j = 0; j < p; ++j) {
    graphics::DiagramStroke stroke;
    stroke.arrow = true;
    stroke.width = 1.2;
    stroke.color = {100, 116, 139};
    d.path({{ix[j], -1.25}, {ix[j], -0.37}}, stroke);
    d.text({ix[j], -1.6}, std::format("{:.2f}", s.uniquenesses[j]), 13, {71, 85, 105});
  }
  d.text({ix.empty() ? 0.0 : -1.6, -1.6}, "unique", 13, {71, 85, 105});
  if (s.factor_correlation.rows() == k)
    for (std::size_t a = 0; a < k; ++a)
      for (std::size_t b = a + 1; b < k; ++b) {
        const double x0 = fx[a], x1 = fx[b], top = fy + 0.65;
        const double h = 1.0 + 0.35 * std::abs(static_cast<double>(b) - static_cast<double>(a));
        std::vector<graphics::DiagramPoint> arc;
        for (int i = 0; i <= 24; ++i) {
          const double t = i / 24.0;
          arc.push_back({(1 - t) * (1 - t) * x0 + 2 * t * (1 - t) * 0.5 * (x0 + x1) + t * t * x1,
                         top + 2 * t * (1 - t) * 2 * h});
        }
        graphics::DiagramStroke stroke;
        stroke.arrow = true;
        stroke.width = 1.4;
        stroke.color = {100, 116, 139};
        d.path(arc, stroke);
        d.path({arc[1], arc[0]}, stroke);
        d.label({0.5 * (x0 + x1), top + h}, std::format("{:.2f}", s.factor_correlation(a, b)), 13, {51, 65, 85});
      }
  return d;
}

RLayout plot_rotation_comparison(const DenseMatrix<double>& unrotated, const std::vector<std::string>& indicators) {
  const std::size_t p = unrotated.rows(), k = unrotated.cols();
  if (k < 2 || indicators.size() != p) throw std::invalid_argument("plot_rotation_comparison: need two factors and one name per row");
  // Align columns: positive column sums, ordered by the first row with the largest loading.
  const auto align = [&](DenseMatrix<double> m, DenseMatrix<double>* phi) {
    std::vector<std::size_t> cols(k);
    std::iota(cols.begin(), cols.end(), 0);
    std::vector<double> sign(k, 1.0);
    std::vector<std::size_t> lead(k, 0);
    for (std::size_t a = 0; a < k; ++a) {
      double sum = 0, best = -1;
      for (std::size_t j = 0; j < p; ++j) {
        sum += m(j, a);
        if (std::abs(m(j, a)) > best) best = std::abs(m(j, a)), lead[a] = j;
      }
      sign[a] = sum < 0 ? -1.0 : 1.0;
    }
    std::ranges::stable_sort(cols, [&](auto a, auto b) { return lead[a] < lead[b]; });
    DenseMatrix<double> out(p, k);
    for (std::size_t j = 0; j < p; ++j)
      for (std::size_t a = 0; a < k; ++a) out(j, a) = sign[cols[a]] * m(j, cols[a]);
    if (phi) {
      DenseMatrix<double> f(k, k);
      for (std::size_t a = 0; a < k; ++a)
        for (std::size_t b = 0; b < k; ++b) f(a, b) = sign[cols[a]] * sign[cols[b]] * (*phi)(cols[a], cols[b]);
      *phi = f;
    }
    return out;
  };
  const auto vm = align(varimax_rotation(unrotated), nullptr);
  auto qm = oblimin(unrotated);
  auto pm = promax(unrotated);
  const auto qp = align(qm.pattern, &qm.factor_correlation);
  const auto pp = align(pm.pattern, &pm.factor_correlation);
  std::vector<std::string> cols;
  for (std::size_t a = 0; a < k; ++a) cols.push_back(std::format("F{}", a + 1));
  const auto corr_text = [&](const DenseMatrix<double>& phi) {
    if (k == 2) return std::format("factor correlation {:.2f}", phi(0, 1));
    double big = 0;
    for (std::size_t a = 0; a < k; ++a)
      for (std::size_t b = a + 1; b < k; ++b) big = std::max(big, std::abs(phi(a, b)));
    return std::format("largest |factor correlation| {:.2f}", big);
  };
  const auto panel = [&](const DenseMatrix<double>& m, const std::string& title, const std::string& sub, bool bar) {
    std::vector<std::vector<double>> cells(p, std::vector<double>(k));
    for (std::size_t j = 0; j < p; ++j)
      for (std::size_t a = 0; a < k; ++a) cells[j][a] = m(j, a);
    auto plot = RPlot::create();
    graphics::add_heatmap(plot, cells, {.row_labels = indicators, .col_labels = cols, .scale = signed_unit_scale(),
                                        .show_values = p * k <= 120, .color_bar = bar, .color_bar_label = "loading"});
    plot.title(title).subtitle(sub).x_label("").y_label("");
    return plot;
  };
  auto layout = RLayout::create(1, 4);
  layout.add(panel(unrotated, "Unrotated", "orthogonal", false))
      .add(panel(vm, "Varimax", "orthogonal", false))
      .add(panel(qp, "Quartimin pattern", corr_text(qm.factor_correlation), false))
      .add(panel(pp, "Promax pattern", corr_text(pm.factor_correlation), true));
  layout.size(1500, std::max<std::size_t>(380, 140 + 30 * p)).fit_panels();
  return layout;
}


// ---------------------------------------------------------------- shared geometry

namespace {


RGBA with_alpha(RGBA c, double a) {
  c.alpha = a;
  return c;
}

} // namespace

// ---------------------------------------------------------------- canonical correlation

RLayout plot_canonical_correlation(const CanonicalCorrelationFit& fit, const std::vector<std::string>& x_names,
                                   const std::vector<std::string>& y_names, std::size_t pairs) {
  const std::size_t px = fit.x_loadings.rows(), py = fit.y_loadings.rows(), m = fit.correlations.size();
  if (x_names.size() != px || y_names.size() != py || pairs == 0 || m == 0)
    throw std::invalid_argument("plot_canonical_correlation: names must match the views and pairs must be positive");
  pairs = std::min(pairs, m);
  std::vector<RPlot> panels;
  for (std::size_t k = 0; k < pairs; ++k) {
    std::vector<double> u(fit.x_scores.rows()), v(fit.y_scores.rows());
    for (std::size_t i = 0; i < u.size(); ++i) u[i] = fit.x_scores(i, k), v[i] = fit.y_scores(i, k);
    auto plot = RPlot::create();
    plot.points(u, v, kPoint, 4.0);
    const auto [lo, hi] = std::ranges::minmax(u);
    double su = 0, sv = 0, suv = 0, mu = 0, mv = 0;
    for (std::size_t i = 0; i < u.size(); ++i) mu += u[i] / u.size(), mv += v[i] / v.size();
    for (std::size_t i = 0; i < u.size(); ++i) su += (u[i] - mu) * (u[i] - mu), sv += (v[i] - mv) * (v[i] - mv), suv += (u[i] - mu) * (v[i] - mv);
    const double slope = su > 0 ? suv / su : 0.0;
    plot.lines({lo, hi}, {mv + slope * (lo - mu), mv + slope * (hi - mu)}, kRed, 1.6);
    std::string sub = std::format("canonical correlation {:.3f}", fit.correlations[k]);
    if (k < fit.sequential_tests.size())
      sub += std::format("; Wilks test of pairs {}+: p {}", k + 1,
                         fit.sequential_tests[k].p_value < 1e-4 ? std::string("< 0.0001")
                                                                : "= " + graphics::format_value(fit.sequential_tests[k].p_value, 3));
    plot.title(std::format("Canonical pair {}", k + 1)).subtitle(sub)
        .x_label(std::format("U{} (first view)", k + 1)).y_label(std::format("V{} (second view)", k + 1));
    panels.push_back(std::move(plot));
  }
  // Loadings heatmap: rows are variables of both views.
  std::vector<std::vector<double>> cells;
  std::vector<std::string> rows, cols;
  for (std::size_t j = 0; j < px; ++j) {
    rows.push_back(x_names[j]);
    std::vector<double> r;
    for (std::size_t k = 0; k < pairs; ++k) r.push_back(fit.x_loadings(j, k));
    cells.push_back(r);
  }
  for (std::size_t j = 0; j < py; ++j) {
    rows.push_back(y_names[j]);
    std::vector<double> r;
    for (std::size_t k = 0; k < pairs; ++k) r.push_back(fit.y_loadings(j, k));
    cells.push_back(r);
  }
  for (std::size_t k = 0; k < pairs; ++k) cols.push_back(std::format("pair {}", k + 1));
  auto heat = RPlot::create();
  graphics::add_heatmap(heat, cells, {.row_labels = rows, .col_labels = cols, .scale = signed_unit_scale(),
                                      .show_values = true, .color_bar_label = "loading"});
  heat.title("Canonical loadings").subtitle("first view above, second view below").x_label("").y_label("");
  panels.push_back(std::move(heat));
  // Helio plot of the first pair: first view on the left half, second view on the right half.
  auto helio = RPlot::create();
  std::vector<double> cx, cy, ix, iy;
  for (int k = 0; k <= 120; ++k) {
    const double t = 2 * std::numbers::pi * k / 120.0;
    cx.push_back(std::cos(t)), cy.push_back(std::sin(t)), ix.push_back(0.5 * std::cos(t)), iy.push_back(0.5 * std::sin(t));
  }
  helio.lines(cx, cy, kGrey, 1.2).lines(ix, iy, kLight, 0.8);
  helio.lines({0, 0}, {-1.6, 1.6}, kLight, 0.8);
  const auto spoke = [&](double angle, double loading, const std::string& name, double width) {
    const double r0 = 1.0, r1 = 1.0 + 0.5 * loading, c = std::cos(angle), s = std::sin(angle), tc = -s, ts = c;
    const double h = 0.5 * width;
    helio.polygon({r0 * c - h * tc, r1 * c - h * tc, r1 * c + h * tc, r0 * c + h * tc},
                  {r0 * s - h * ts, r1 * s - h * ts, r1 * s + h * ts, r0 * s + h * ts}, loading >= 0 ? kBlue : kRed, true);
    const double rl = 1.65;
    helio.text(rl * c, rl * s, name, kInk, 11);
  };
  const auto place = [&](std::size_t count, double from, double to, const auto& get, const std::vector<std::string>& names) {
    for (std::size_t j = 0; j < count; ++j) {
      const double t = count == 1 ? 0.5 : static_cast<double>(j) / static_cast<double>(count - 1);
      spoke(from + t * (to - from), get(j), names[j], std::min(0.18, 1.6 / static_cast<double>(px + py)));
    }
  };
  place(px, 0.6 * std::numbers::pi, 1.4 * std::numbers::pi, [&](std::size_t j) { return fit.x_loadings(j, 0); }, x_names);
  place(py, 0.4 * std::numbers::pi, -0.4 * std::numbers::pi, [&](std::size_t j) { return fit.y_loadings(j, 0); }, y_names);
  helio.x_limits(-2.1, 2.1).y_limits(-1.9, 1.9).aspect(1.0).hide_axes();
  helio.title("Helio plot, pair 1").subtitle("outer circle: loading 0; bars reach ±1 at half the radius");
  panels.push_back(std::move(helio));
  return grid_of(panels, 460, std::max<std::size_t>(420, 120 + 26 * (px + py)));
}

// ---------------------------------------------------------------- discriminant analysis

RPlot plot_discriminant_regions(const DenseMatrix<double>& x, const std::vector<std::string>& labels,
                                const TwoPredictorClassifier& classify, const std::vector<std::string>& names,
                                const std::string& title, std::size_t grid) {
  const std::size_t n = x.rows();
  if (x.cols() != 2 || labels.size() != n || names.size() != 2 || n == 0 || grid < 2)
    throw std::invalid_argument("plot_discriminant_regions: need n × 2 predictors, one label per row and two names");
  const auto levels = sorted_levels(labels);
  const auto index_of = [&](const std::string& l) {
    return static_cast<std::size_t>(std::ranges::find(levels, l) - levels.begin());
  };
  double x0 = x(0, 0), x1 = x0, y0 = x(0, 1), y1 = y0;
  for (std::size_t i = 0; i < n; ++i) x0 = std::min(x0, x(i, 0)), x1 = std::max(x1, x(i, 0)), y0 = std::min(y0, x(i, 1)), y1 = std::max(y1, x(i, 1));
  const double padx = 0.08 * std::max(x1 - x0, 1e-12), pady = 0.08 * std::max(y1 - y0, 1e-12);
  x0 -= padx, x1 += padx, y0 -= pady, y1 += 3 * pady;  // headroom for the legend
  // Classify the whole grid in one call, then look cells up by position.
  DenseMatrix<double> g(grid * grid, 2);
  const double dx = (x1 - x0) / static_cast<double>(grid), dy = (y1 - y0) / static_cast<double>(grid);
  for (std::size_t a = 0; a < grid; ++a)
    for (std::size_t b = 0; b < grid; ++b) g(a * grid + b, 0) = x0 + (a + 0.5) * dx, g(a * grid + b, 1) = y0 + (b + 0.5) * dy;
  const auto predicted = classify(g);
  if (predicted.size() != grid * grid) throw std::invalid_argument("plot_discriminant_regions: one prediction per grid point");
  std::vector<graphics::RGB> fills;
  for (std::size_t c = 0; c < levels.size(); ++c) fills.push_back(graphics::tint(graphics::class_color(c), 0.75));
  auto plot = RPlot::create();
  graphics::add_class_regions(plot, [&](double u, double v) {
    const auto a = std::min(grid - 1, static_cast<std::size_t>(std::max(0.0, (u - x0) / dx)));
    const auto b = std::min(grid - 1, static_cast<std::size_t>(std::max(0.0, (v - y0) / dy)));
    return index_of(predicted[a * grid + b]);
  }, {x0, x1, y0, y1}, grid, fills);
  const double r95 = std::sqrt(random::chi_squared_quantile(0.95, 2));
  std::size_t wrong = 0;
  const auto fitted = classify(x);
  for (std::size_t i = 0; i < n; ++i) wrong += fitted[i] != labels[i];
  for (std::size_t c = 0; c < levels.size(); ++c) {
    std::vector<double> px, py;
    for (std::size_t i = 0; i < n; ++i)
      if (index_of(labels[i]) == c) px.push_back(x(i, 0)), py.push_back(x(i, 1));
    plot.points(px, py, levels[c], with_alpha(graphics::class_color(c), 0.85), 4.5).marker(graphics::class_marker(c));
    if (px.size() >= 3) {
      double mx = 0, my = 0, sxx = 0, sxy = 0, syy = 0;
      for (std::size_t i = 0; i < px.size(); ++i) mx += px[i] / px.size(), my += py[i] / py.size();
      for (std::size_t i = 0; i < px.size(); ++i)
        sxx += (px[i] - mx) * (px[i] - mx), sxy += (px[i] - mx) * (py[i] - my), syy += (py[i] - my) * (py[i] - my);
      const double d = static_cast<double>(px.size() - 1);
      const auto [ex, ey] = ellipse_points(mx, my, sxx / d, sxy / d, syy / d, r95);
      plot.lines(ex, ey, graphics::class_color(c), 1.6);
    }
  }
  plot.x_limits(x0, x1).y_limits(y0, y1);
  plot.title(title).subtitle(std::format("training error {:.1f}%; ellipses hold 95% of each class", 100.0 * wrong / n))
      .x_label(names[0]).y_label(names[1]).size(680, 560);
  return plot;
}

RPlot plot_discriminant_regions(const LDA& fit, const dstruct::DataFrame& data) {
  const auto& names = fit.predictor_names();
  if (names.size() != 2) throw std::invalid_argument("plot_discriminant_regions: the LDA must have exactly two predictors");
  const auto prediction = fit.predict(data);
  std::vector<std::size_t> rows;
  for (std::size_t i = 0; i < prediction.size(); ++i)
    if (!prediction[i].empty()) rows.push_back(i);
  DenseMatrix<double> x(rows.size(), 2);
  std::vector<std::string> labels;
  const auto a = data.get_column<double>(names[0]).values(), b = data.get_column<double>(names[1]).values();
  const auto response = fit.response_name();
  for (std::size_t r = 0; r < rows.size(); ++r) {
    x(r, 0) = a[rows[r]], x(r, 1) = b[rows[r]];
    labels.push_back(data.string_at(response, rows[r]));
  }
  return plot_discriminant_regions(x, labels, [&](const DenseMatrix<double>& g) {
    dstruct::DataFrame frame;
    std::vector<double> u(g.rows()), v(g.rows());
    for (std::size_t i = 0; i < g.rows(); ++i) u[i] = g(i, 0), v[i] = g(i, 1);
    frame.add_column(names[0], u);
    frame.add_column(names[1], v);
    return fit.predict(frame);
  }, names, "Linear discriminant regions");
}

DiscriminantGrid discriminant_grid(const DenseMatrix<double>& x, const std::vector<std::string>& labels,
                                   const std::vector<double>& pooling, const std::vector<double>& shrinkage,
                                   std::size_t folds, std::uint64_t seed) {
  const std::size_t n = x.rows(), p = x.cols();
  if (labels.size() != n || pooling.empty() || shrinkage.empty() || folds < 2 || folds > n)
    throw std::invalid_argument("discriminant_grid: one label per row, nonempty grids and 2 ≤ folds ≤ n");
  for (double v : pooling) if (!(v >= 0 && v <= 1)) throw std::invalid_argument("discriminant_grid: pooling must be in [0, 1]");
  for (double v : shrinkage) if (!(v >= 0 && v <= 1)) throw std::invalid_argument("discriminant_grid: shrinkage must be in [0, 1]");
  // Stratified fold assignment.
  std::mt19937_64 rng(seed);
  std::vector<std::size_t> fold(n);
  for (const auto& level : sorted_levels(labels)) {
    std::vector<std::size_t> idx;
    for (std::size_t i = 0; i < n; ++i)
      if (labels[i] == level) idx.push_back(i);
    std::ranges::shuffle(idx, rng);
    for (std::size_t k = 0; k < idx.size(); ++k) fold[idx[k]] = k % folds;
  }
  DiscriminantGrid g{pooling, shrinkage, std::vector<std::vector<double>>(pooling.size(), std::vector<double>(shrinkage.size(), 0.0)), 0, 0, folds};
  for (std::size_t f = 0; f < folds; ++f) {
    std::vector<std::size_t> train, test;
    for (std::size_t i = 0; i < n; ++i) (fold[i] == f ? test : train).push_back(i);
    if (test.empty()) continue;
    DenseMatrix<double> xt(train.size(), p), xv(test.size(), p);
    std::vector<std::string> yt;
    for (std::size_t r = 0; r < train.size(); ++r) {
      for (std::size_t j = 0; j < p; ++j) xt(r, j) = x(train[r], j);
      yt.push_back(labels[train[r]]);
    }
    for (std::size_t r = 0; r < test.size(); ++r)
      for (std::size_t j = 0; j < p; ++j) xv(r, j) = x(test[r], j);
    for (std::size_t a = 0; a < pooling.size(); ++a)
      for (std::size_t b = 0; b < shrinkage.size(); ++b) {
        std::size_t wrong = test.size();
        try {
          const auto fit = fit_regularized_discriminant(xt, yt, {.pooling = pooling[a], .shrinkage = shrinkage[b]});
          const auto pred = fit.predict(xv).class_label;
          wrong = 0;
          for (std::size_t r = 0; r < test.size(); ++r) wrong += pred[r] != labels[test[r]];
        } catch (const std::exception&) {
          // A singular class covariance (for example QDA with a tiny class) counts every test row as an error.
        }
        g.error[a][b] += static_cast<double>(wrong) / static_cast<double>(n);
      }
  }
  double best = std::numeric_limits<double>::infinity();
  for (std::size_t a = 0; a < pooling.size(); ++a)
    for (std::size_t b = 0; b < shrinkage.size(); ++b)
      if (g.error[a][b] < best - 1e-12) best = g.error[a][b], g.best_pooling = a, g.best_shrinkage = b;
  return g;
}

RPlot plot_discriminant_grid(const DiscriminantGrid& g) {
  const std::size_t a = g.pooling.size(), b = g.shrinkage.size();
  if (a == 0 || b == 0 || g.error.size() != a) throw std::invalid_argument("plot_discriminant_grid: empty grid");
  std::vector<std::vector<double>> cells;
  std::vector<std::string> rows, cols;
  for (std::size_t i = a; i-- > 0;) {  // pooling increases upwards
    rows.push_back(graphics::format_value(g.pooling[i], 3));
    std::vector<double> r;
    for (std::size_t j = 0; j < b; ++j) r.push_back(100 * g.error[i][j]);
    cells.push_back(r);
  }
  for (double s : g.shrinkage) cols.push_back(graphics::format_value(s, 3));
  double lo = cells[0][0], hi = lo;
  for (const auto& r : cells)
    for (double v : r) lo = std::min(lo, v), hi = std::max(hi, v);
  std::vector<std::vector<std::string>> text(a, std::vector<std::string>(b));
  for (std::size_t i = 0; i < a; ++i)
    for (std::size_t j = 0; j < b; ++j) {
      text[i][j] = std::format("{:.1f}", cells[i][j]);
      if (a - 1 - i == g.best_pooling && j == g.best_shrinkage) text[i][j] = "[" + text[i][j] + "]";
    }
  auto plot = RPlot::create();
  graphics::add_heatmap(plot, cells, {.row_labels = rows, .col_labels = cols,
                                      .scale = graphics::ColorScale::sequential(lo, hi > lo ? hi : lo + 1),
                                      .show_values = true, .cell_text = text, .color_bar_label = "error %"});
  plot.title("Cross-validated error").x_label("Shrinkage towards a scaled identity").y_label("Pooling (0 = QDA, 1 = LDA)")
      .subtitle(std::format("smallest error {:.1f}% at pooling {}, shrinkage {}", 100 * g.error[g.best_pooling][g.best_shrinkage],
                            graphics::format_value(g.pooling[g.best_pooling], 3), graphics::format_value(g.shrinkage[g.best_shrinkage], 3)))
      .size(720, 120 + 48 * a);
  return plot;
}

// ---------------------------------------------------------------- MANOVA and Hotelling

RPlot plot_he(const DenseMatrix<double>& y, const std::vector<std::string>& groups, const std::vector<std::string>& names,
              std::size_t first, std::size_t second, double alpha) {
  const std::size_t n = y.rows(), p = y.cols();
  if (groups.size() != n || names.size() != p || first >= p || second >= p || first == second)
    throw std::invalid_argument("plot_he: sizes or response indices are invalid");
  if (!(alpha > 0 && alpha < 1)) throw std::invalid_argument("plot_he: alpha must be in (0, 1)");
  const auto levels = sorted_levels(groups);
  const std::size_t g = levels.size();
  if (g < 2 || n <= g) throw std::invalid_argument("plot_he: need two groups and more rows than groups");
  std::vector<double> grand(p, 0.0);
  std::vector<std::vector<double>> means(g, std::vector<double>(p, 0.0));
  std::vector<std::size_t> count(g, 0), gi(n);
  for (std::size_t i = 0; i < n; ++i) {
    gi[i] = static_cast<std::size_t>(std::ranges::find(levels, groups[i]) - levels.begin());
    ++count[gi[i]];
    for (std::size_t j = 0; j < p; ++j) grand[j] += y(i, j) / n, means[gi[i]][j] += y(i, j);
  }
  for (std::size_t c = 0; c < g; ++c)
    for (std::size_t j = 0; j < p; ++j) means[c][j] /= static_cast<double>(count[c]);
  DenseMatrix<double> h(p, p, 0.0), e(p, p, 0.0);
  for (std::size_t c = 0; c < g; ++c)
    for (std::size_t j = 0; j < p; ++j)
      for (std::size_t l = 0; l < p; ++l) h(j, l) += count[c] * (means[c][j] - grand[j]) * (means[c][l] - grand[l]);
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < p; ++j)
      for (std::size_t l = 0; l < p; ++l) e(j, l) += (y(i, j) - means[gi[i]][j]) * (y(i, l) - means[gi[i]][l]);
  const double dfe = static_cast<double>(n - g), dfh = static_cast<double>(g - 1);
  // Roy's largest-root critical value via its upper-bound F approximation.
  const double d = std::max(static_cast<double>(p), dfh), df2 = dfe - d + dfh;
  const double lambda = df2 > 0 ? random::f_quantile(1 - alpha, d, df2) * d / df2 : std::numeric_limits<double>::infinity();
  const auto sub = [&](const DenseMatrix<double>& m, double scale) {
    return std::array<double, 3>{m(first, first) / scale, m(first, second) / scale, m(second, second) / scale};
  };
  const auto es = sub(e, dfe), hs = sub(h, lambda * dfe);
  const double cx = grand[first], cy = grand[second];
  auto plot = RPlot::create();
  const auto [ex, ey] = ellipse_points(cx, cy, es[0], es[1], es[2], 1.0);
  const auto [hx, hy] = ellipse_points(cx, cy, hs[0], hs[1], hs[2], 1.0);
  plot.line(ex, ey, "error (within-group SD)", kGrey, 2.0).line(hx, hy, "groups (Roy, α = " + graphics::format_value(alpha, 3) + ")", kRed, 2.4);
  std::vector<double> mx, my;
  for (std::size_t c = 0; c < g; ++c) mx.push_back(means[c][first]), my.push_back(means[c][second]);
  plot.points(mx, my, kRed, 6.0);
  for (std::size_t c = 0; c < g; ++c) plot.text(mx[c], my[c] + 0.05 * std::sqrt(std::max(es[2], 1e-300)) * 3, levels[c], kInk, 12);
  plot.points({cx}, {cy}, kInk, 4.0);
  // Are the means significant? Pillai etc. from the full test, for the subtitle.
  std::vector<std::int64_t> codes(n);
  for (std::size_t i = 0; i < n; ++i) codes[i] = static_cast<std::int64_t>(gi[i]);
  std::string sub_text = "H leaves E when Roy's test rejects";
  try {
    const auto m = one_way_manova(y, codes);
    if (m.pillai.reference)
      sub_text = std::format("Pillai {:.3f}, p {}; H leaves E when Roy's test rejects", m.pillai.statistic,
                             m.pillai.reference->p_value < 1e-4 ? std::string("< 0.0001") : "= " + graphics::format_value(m.pillai.reference->p_value, 3));
  } catch (const std::exception&) {
  }
  plot.title("HE plot").subtitle(sub_text).x_label(names[first]).y_label(names[second]).size(680, 560);
  return plot;
}

RPlot plot_mean_differences(const DenseMatrix<double>& a, const DenseMatrix<double>& b, const std::vector<std::string>& names,
                            double level) {
  const std::size_t p = a.cols(), n1 = a.rows(), n2 = b.rows();
  if (b.cols() != p || names.size() != p || p == 0) throw std::invalid_argument("plot_mean_differences: column counts and names must match");
  if (n1 + n2 < p + 2 || n1 < 1 || n2 < 1) throw std::invalid_argument("plot_mean_differences: too few rows");
  if (!(level > 0 && level < 1)) throw std::invalid_argument("plot_mean_differences: level must be in (0, 1)");
  std::vector<double> m1(p, 0.0), m2(p, 0.0), var(p, 0.0);
  for (std::size_t j = 0; j < p; ++j) {
    for (std::size_t i = 0; i < n1; ++i) m1[j] += a(i, j) / n1;
    for (std::size_t i = 0; i < n2; ++i) m2[j] += b(i, j) / n2;
    double ss = 0;
    for (std::size_t i = 0; i < n1; ++i) ss += (a(i, j) - m1[j]) * (a(i, j) - m1[j]);
    for (std::size_t i = 0; i < n2; ++i) ss += (b(i, j) - m2[j]) * (b(i, j) - m2[j]);
    var[j] = ss / static_cast<double>(n1 + n2 - 2);
  }
  const double nu = static_cast<double>(n1 + n2 - 2), pp = static_cast<double>(p);
  const double t2 = pp * nu / (nu - pp + 1) * random::f_quantile(level, pp, nu - pp + 1);
  const double bonf = random::student_t_quantile(1 - (1 - level) / (2 * pp), nu);
  const double scale = 1.0 / n1 + 1.0 / n2;
  auto plot = RPlot::create();
  std::vector<double> d(p), y(p), lo(p), hi(p), blo(p), bhi(p);
  for (std::size_t j = 0; j < p; ++j) {
    const std::size_t row = p - 1 - j;
    d[row] = m1[j] - m2[j];
    y[row] = static_cast<double>(row);
    const double se = std::sqrt(var[j] * scale);
    lo[row] = d[row] - std::sqrt(t2) * se, hi[row] = d[row] + std::sqrt(t2) * se;
    blo[row] = d[row] - bonf * se, bhi[row] = d[row] + bonf * se;
  }
  std::vector<double> yu(p), yd(p);
  for (std::size_t r = 0; r < p; ++r) yu[r] = y[r] + 0.12, yd[r] = y[r] - 0.12;
  plot.segments(lo, yu, hi, yu, kGrey, 2.2).segments(blo, yd, bhi, yd, kBlue, 2.2);
  plot.points(d, y, kInk, 6.0);
  plot.lines({0, 0}, {-0.7, pp - 0.3}, kRed, 1.2);
  plot.legend({std::format("T² simultaneous {:.0f}%", 100 * level), std::format("Bonferroni {:.0f}%", 100 * level)}, {kGrey, kBlue});
  std::vector<std::string> rows(names.rbegin(), names.rend());
  label_rows(plot, rows);
  plot.y_limits(-0.7, pp + 0.4);
  fit_row_labels(plot, rows, true);
  const auto test = hotelling_t2_two_sample(a, b);
  plot.title("Mean differences").subtitle(std::format("first − second; T² = {:.2f}, p {}", test.t_squared,
                                                      test.p_value < 1e-4 ? std::string("< 0.0001") : "= " + graphics::format_value(test.p_value, 3)))
      .x_label("Difference in means").y_label("").size(700, 160 + 60 * p);
  return plot;
}

// ---------------------------------------------------------------- distances

RLayout plot_mahalanobis(const DenseMatrix<double>& x, const std::vector<std::string>& labels, double level,
                         const MCDOptions& options) {
  const std::size_t n = x.rows(), p = x.cols();
  if (!labels.empty() && labels.size() != n) throw std::invalid_argument("plot_mahalanobis: one label per row");
  if (!(level > 0 && level < 1)) throw std::invalid_argument("plot_mahalanobis: level must be in (0, 1)");
  if (n <= p) throw std::invalid_argument("plot_mahalanobis: need more rows than columns");
  std::vector<double> mean(p, 0.0);
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < p; ++j) mean[j] += x(i, j) / n;
  DenseMatrix<double> cov(p, p, 0.0);
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < p; ++j)
      for (std::size_t l = 0; l < p; ++l) cov(j, l) += (x(i, j) - mean[j]) * (x(i, l) - mean[l]) / (n - 1);
  const auto squared = [&](const std::vector<double>& centre, const DenseMatrix<double>& s) {
    const auto chol = linalg::cholesky(s);
    if (!chol.ok) throw std::invalid_argument("plot_mahalanobis: singular covariance");
    std::vector<double> out(n);
    for (std::size_t i = 0; i < n; ++i) {
      std::vector<double> r(p);
      for (std::size_t j = 0; j < p; ++j) r[j] = x(i, j) - centre[j];
      const auto w = chol.solve(r);
      double q = 0;
      for (std::size_t j = 0; j < p; ++j) q += r[j] * w[j];
      out[i] = q;
    }
    return out;
  };
  const auto classical = squared(mean, cov);
  const auto mcd = minimum_covariance_determinant(x, options);
  const auto robust = squared(mcd.location, mcd.covariance);
  const double cut = std::sqrt(random::chi_squared_quantile(level, static_cast<double>(p)));
  auto scatter = RPlot::create();
  std::vector<double> cd(n), rd(n);
  for (std::size_t i = 0; i < n; ++i) cd[i] = std::sqrt(classical[i]), rd[i] = std::sqrt(robust[i]);
  const double xmax = 1.1 * std::max(std::ranges::max(cd), cut), ymax = 1.1 * std::max(std::ranges::max(rd), cut);
  // Repeated labels name groups: colour the points by group instead of writing labels.
  const auto levels = labels.empty() ? std::vector<std::string>{} : sorted_levels(labels);
  const bool grouped = !labels.empty() && levels.size() < labels.size();
  const auto cut_color = grouped ? kGrey : kRed;  // keep red free for a group colour
  scatter.lines({cut, cut}, {0, ymax}, cut_color, 1.2).lines({0, xmax}, {cut, cut}, cut_color, 1.2);
  scatter.lines({0, std::min(xmax, ymax)}, {0, std::min(xmax, ymax)}, kLight, 1.0);
  if (grouped) {
    for (std::size_t g = 0; g < levels.size(); ++g) {
      std::vector<double> gx, gy;
      for (std::size_t i = 0; i < n; ++i)
        if (labels[i] == levels[g]) gx.push_back(cd[i]), gy.push_back(rd[i]);
      scatter.points(gx, gy, levels[g], graphics::class_color(g), 4.0).marker(graphics::class_marker(g));
    }
  } else {
    scatter.points(cd, rd, kPoint, 4.0);
  }
  std::vector<double> lx, ly;
  std::vector<std::string> lt;
  std::size_t flagged_c = 0, flagged_r = 0;
  for (std::size_t i = 0; i < n; ++i) {
    flagged_c += cd[i] > cut, flagged_r += rd[i] > cut;
    if (!grouped && (cd[i] > cut || rd[i] > cut))
      lx.push_back(cd[i] + 0.03 * xmax), ly.push_back(rd[i] + 0.03 * ymax), lt.push_back(labels.empty() ? std::to_string(i + 1) : labels[i]);
  }
  spread_labels(lx, ly, 0.05 * xmax, 0.04 * ymax);
  for (std::size_t i = 0; i < lt.size(); ++i) scatter.text(lx[i], ly[i], lt[i], kInk, 11);
  scatter.x_limits(0, xmax).y_limits(0, grouped ? 1.15 * ymax : ymax);
  scatter.title("Classical and robust distances")
      .subtitle(std::format("cut-off √χ²({}, {}) = {:.2f}; flagged: {} classical, {} robust", p,
                            graphics::format_value(level, 3), cut, flagged_c, flagged_r))
      .x_label("Mahalanobis distance").y_label("Robust (MCD) distance");
  auto qq = RPlot::create();
  auto sorted = classical;
  std::ranges::sort(sorted);
  std::vector<double> q(n);
  for (std::size_t i = 0; i < n; ++i) q[i] = random::chi_squared_quantile((i + 0.5) / n, static_cast<double>(p));
  qq.abline(0, 1, kRed, 1.4).points(q, sorted, kPoint, 4.0);
  qq.title("Chi-square QQ plot").subtitle(std::format("classical squared distances against χ²({})", p))
      .x_label("Chi-square quantile").y_label("Squared distance");
  auto layout = RLayout::create(1, 2);
  layout.add(scatter).add(qq).size(1150, 480).fit_panels();
  return layout;
}

RPlot plot_pcoa(const Dispersion& disp, const std::vector<std::string>& groups, const Permanova& permanova) {
  const auto& c = disp.coordinates;
  const std::size_t n = c.rows();
  if (groups.size() != n || c.cols() < 2) throw std::invalid_argument("plot_pcoa: one group per row and two axes are needed");
  const auto levels = sorted_levels(groups);
  double positive = 0;
  for (double e : disp.eigenvalues) positive += std::max(e, 0.0);
  auto plot = RPlot::create();
  for (std::size_t g = 0; g < levels.size(); ++g) {
    std::vector<double> px, py;
    for (std::size_t i = 0; i < n; ++i)
      if (groups[i] == levels[g]) px.push_back(c(i, 0)), py.push_back(c(i, 1));
    if (px.empty()) continue;
    double mx = 0, my = 0;
    for (std::size_t i = 0; i < px.size(); ++i) mx += px[i] / px.size(), my += py[i] / py.size();
    const auto color = graphics::class_color(g);
    std::vector<double> cx(px.size(), mx), cy(px.size(), my);
    plot.segments(cx, cy, px, py, with_alpha(color, 0.45), 1.0);
    plot.points(px, py, levels[g], with_alpha(color, 0.85), 4.5);
    plot.points({mx}, {my}, color, 8.0);
    if (px.size() >= 3) {
      double sxx = 0, sxy = 0, syy = 0;
      for (std::size_t i = 0; i < px.size(); ++i) sxx += (px[i] - mx) * (px[i] - mx), sxy += (px[i] - mx) * (py[i] - my), syy += (py[i] - my) * (py[i] - my);
      const double d = static_cast<double>(px.size() - 1);
      const auto [ex, ey] = ellipse_points(mx, my, sxx / d, sxy / d, syy / d, 1.0);
      plot.lines(ex, ey, color, 1.6);
    }
  }
  std::string sub = std::format("dispersion test p = {}", graphics::format_value(
                                    std::isnan(disp.permutation_p_value) ? disp.parametric_p_value : disp.permutation_p_value, 3));
  if (!permanova.rows.empty())
    sub = std::format("PERMANOVA R² = {:.2f}, p = {}; ", permanova.rows.front().r_squared,
                      graphics::format_value(permanova.rows.front().p_value, 3)) + sub;
  const auto pct = [&](std::size_t k) {
    return positive > 0 && k < disp.eigenvalues.size() ? std::format(" ({:.1f}%)", 100 * std::max(disp.eigenvalues[k], 0.0) / positive) : std::string();
  };
  plot.aspect(1.0);
  plot.title("Principal coordinates").subtitle(sub).x_label("PCoA 1" + pct(0)).y_label("PCoA 2" + pct(1)).size(680, 600);
  return plot;
}

} // namespace datamunge::stats
