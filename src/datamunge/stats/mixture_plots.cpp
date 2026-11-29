/// @file mixture_plots.cpp
/// @brief Gaussian mixture ellipses, information-criterion curves and classification uncertainty.

#include <datamunge/stats/mixture_plots.hpp>

#include <datamunge/plot/class_regions.hpp>
#include <datamunge/plot/heatmap.hpp>
#include <datamunge/plot/palette.hpp>

#include <algorithm>
#include <cmath>
#include <format>
#include <limits>
#include <map>
#include <numbers>
#include <stdexcept>

namespace datamunge::stats {

std::pair<std::vector<double>, std::vector<double>> gaussian_ellipse(const GaussianComponent2D& c, double mass, std::size_t segments) {
  if (!(mass > 0 && mass < 1)) throw std::invalid_argument("gaussian_ellipse: mass must be in (0, 1)");
  if (segments < 3) throw std::invalid_argument("gaussian_ellipse: at least 3 segments");
  if (!(c.var_x > 0) || !(c.var_x * c.var_y - c.cov_xy * c.cov_xy > 0)) throw std::invalid_argument("gaussian_ellipse: covariance must be positive definite");
  const double r = std::sqrt(-2 * std::log(1 - mass));
  const double l11 = std::sqrt(c.var_x), l21 = c.cov_xy / l11, l22 = std::sqrt(c.var_y - l21 * l21);
  std::pair<std::vector<double>, std::vector<double>> out;
  for (std::size_t s = 0; s <= segments; ++s) {
    const double a = 2 * std::numbers::pi * static_cast<double>(s % segments) / static_cast<double>(segments);
    const double u = r * std::cos(a), v = r * std::sin(a);
    out.first.push_back(c.mean_x + l11 * u), out.second.push_back(c.mean_y + l21 * u + l22 * v);
  }
  return out;
}

namespace {
std::vector<std::size_t> map_labels(const linalg::DenseMatrix<double>& r) {
  std::vector<std::size_t> out(r.rows());
  for (std::size_t i = 0; i < r.rows(); ++i)
    for (std::size_t k = 1; k < r.cols(); ++k)
      if (r(i, k) > r(i, out[i])) out[i] = k;
  return out;
}
} // namespace

graphics::RPlot plot_mixture_components(const std::vector<double>& x, const std::vector<double>& y, const std::vector<GaussianComponent2D>& comps,
                                        const linalg::DenseMatrix<double>& resp, const std::string& x_label, const std::string& y_label) {
  if (comps.empty()) throw std::invalid_argument("plot_mixture_components: no components");
  if (y.size() != x.size() || resp.rows() != x.size() || resp.cols() != comps.size())
    throw std::invalid_argument("plot_mixture_components: x, y and responsibilities (rows x components) must match");
  const auto pal = graphics::class_palette();
  const auto lab = map_labels(resp);
  auto plot = graphics::RPlot::create();
  std::string weights;
  for (std::size_t k = 0; k < comps.size(); ++k) {
    const auto col = pal[k % pal.size()];
    std::vector<double> px, py;
    for (std::size_t i = 0; i < x.size(); ++i)
      if (lab[i] == k) px.push_back(x[i]), py.push_back(y[i]);
    if (!px.empty())
      plot.points(px, py, std::format("component {} (w = {})", k + 1, graphics::format_value(comps[k].weight, 3)), graphics::tint(col, 0.25), 4.0);
    for (double mass : {0.5, 0.95}) {
      const auto [ex, ey] = gaussian_ellipse(comps[k], mass);
      plot.lines(ex, ey, col, mass == 0.5 ? 2.2 : 1.2);
    }
    plot.points({comps[k].mean_x}, {comps[k].mean_y}, graphics::RGBA{17, 24, 39}, 7.0);
    weights += (weights.empty() ? "" : ", ") + graphics::format_value(comps[k].weight, 3);
  }
  plot.title("Mixture components").subtitle(std::format("{} component{}; weights {}", comps.size(), comps.size() == 1 ? "" : "s", weights))
      .x_label(x_label).y_label(y_label);
  return plot;
}

graphics::RPlot plot_information_criterion(const std::vector<ModelScore>& scores, const std::string& criterion, bool lower, const std::string& size_label) {
  const ModelScore* best = nullptr;
  std::vector<std::string> families;
  std::map<std::string, std::vector<const ModelScore*>> by;
  for (const auto& s : scores) {
    if (!std::isfinite(s.score)) continue;
    if (!by.contains(s.family)) families.push_back(s.family);
    by[s.family].push_back(&s);
    if (!best || (lower ? s.score < best->score : s.score > best->score)) best = &s;
  }
  if (!best) throw std::invalid_argument("plot_information_criterion: no finite score");
  const auto pal = graphics::class_palette();
  auto plot = graphics::RPlot::create();
  const ModelScore* runner = nullptr;  // best model of another family
  for (std::size_t f = 0; f < families.size(); ++f) {
    auto v = by[families[f]];
    std::ranges::sort(v, {}, &ModelScore::size);
    std::vector<double> xs, ys;
    for (const auto* s : v) {
      xs.push_back(s->size), ys.push_back(s->score);
      if (s->family != best->family && (!runner || (lower ? s->score < runner->score : s->score > runner->score))) runner = s;
    }
    const auto col = pal[f % pal.size()];
    plot.lines(xs, ys, families[f], col, 2.2).points(xs, ys, col, 5.0);
  }
  plot.points({best->size}, {best->score}, "best", graphics::RGBA{234, 88, 12}, 10.0);
  std::vector<double> sizes;
  for (const auto& s : scores)
    if (std::isfinite(s.score)) sizes.push_back(s.size);
  std::ranges::sort(sizes);
  sizes.erase(std::unique(sizes.begin(), sizes.end()), sizes.end());
  if (sizes.size() <= 12 && std::ranges::all_of(sizes, [](double v) { return v == std::round(v); })) {
    std::vector<std::string> names;
    for (double v : sizes) names.push_back(graphics::format_value(v, 6));
    plot.x_ticks(sizes, names);
  }
  std::string sub = std::format("best: {} at {} ({} {})", best->family, graphics::format_value(best->size, 4), criterion, graphics::format_value(best->score, 4));
  if (runner)
    sub += std::format("; next family {} at {}, {} {}", runner->family, graphics::format_value(runner->size, 4),
                       graphics::format_value(std::abs(runner->score - best->score), 4), lower ? "higher" : "lower");
  plot.title(std::format("{} by model", criterion)).subtitle(sub).x_label(size_label).y_label(std::format("{} ({} is better)", criterion, lower ? "lower" : "higher"));
  return plot;
}

std::vector<double> classification_uncertainty(const linalg::DenseMatrix<double>& r) {
  std::vector<double> u(r.rows());
  for (std::size_t i = 0; i < r.rows(); ++i) {
    double m = -std::numeric_limits<double>::infinity();
    for (std::size_t k = 0; k < r.cols(); ++k) m = std::max(m, r(i, k));
    u[i] = 1 - m;
  }
  return u;
}

graphics::RPlot plot_classification_uncertainty(const std::vector<double>& x, const std::vector<double>& y, const linalg::DenseMatrix<double>& resp,
                                                double threshold, const std::string& x_label, const std::string& y_label) {
  if (resp.cols() < 2) throw std::invalid_argument("plot_classification_uncertainty: need at least two components");
  if (y.size() != x.size() || resp.rows() != x.size()) throw std::invalid_argument("plot_classification_uncertainty: x, y and responsibilities must match");
  const auto u = classification_uncertainty(resp);
  const auto lab = map_labels(resp);
  const double top = 1 - 1.0 / static_cast<double>(resp.cols());
  const auto pal = graphics::class_palette();
  auto plot = graphics::RPlot::create();
  // Halos first, so the coloured markers sit on top of them.
  std::vector<double> rx, ry, rr;
  std::size_t above = 0;
  for (std::size_t i = 0; i < x.size(); ++i)
    if (u[i] > threshold) rx.push_back(x[i]), ry.push_back(y[i]), rr.push_back(2 + 10 * u[i] / top + 4), ++above;
  if (!rx.empty()) plot.bubbles(rx, ry, rr, std::format("uncertainty > {}", graphics::format_value(threshold, 3)), graphics::RGBA{234, 88, 12, 0.3});
  for (std::size_t k = 0; k < resp.cols(); ++k) {
    std::vector<double> px, py, pr;
    for (std::size_t i = 0; i < x.size(); ++i)
      if (lab[i] == k) px.push_back(x[i]), py.push_back(y[i]), pr.push_back(2 + 10 * u[i] / top);
    if (!px.empty()) plot.bubbles(px, py, pr, std::format("component {}", k + 1), graphics::tint(pal[k % pal.size()], 0.15));
  }
  plot.title("Classification uncertainty")
      .subtitle(std::format("{} of {} points with uncertainty above {}; largest {}", above, x.size(), graphics::format_value(threshold, 3),
                            graphics::format_value(u.empty() ? 0.0 : std::ranges::max(u), 3)))
      .x_label(x_label).y_label(y_label);
  return plot;
}

} // namespace datamunge::stats
