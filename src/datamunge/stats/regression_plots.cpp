/// @file regression_plots.cpp
/// @brief Model-agnostic regression evaluation figures.

#include <datamunge/stats/regression_plots.hpp>

#include <datamunge/plot/density_layers.hpp>
#include <datamunge/plot/heatmap.hpp>
#include <datamunge/plot/palette.hpp>
#include <datamunge/random/distributions.hpp>
#include <datamunge/stats/lowess.hpp>

#include <algorithm>
#include <cmath>
#include <format>
#include <numbers>
#include <numeric>
#include <stdexcept>

namespace datamunge::stats {
namespace {

using graphics::RGBA;
using graphics::RPlot;

constexpr RGBA kPoint{37, 99, 235, 0.65};
constexpr RGBA kSmooth{220, 38, 38};
constexpr RGBA kReference{107, 114, 128};

/// @brief Keeps the pairs where both values are finite.
/// @param a First vector.
/// @param b Second vector.
/// @param who Function name for messages.
/// @return The filtered pair.
/// @throws std::invalid_argument If lengths differ or nothing remains.
std::pair<std::vector<double>, std::vector<double>> finite_pairs(const std::vector<double>& a, const std::vector<double>& b,
                                                                 const char* who) {
  if (a.size() != b.size()) throw std::invalid_argument(std::string(who) + ": lengths differ");
  std::pair<std::vector<double>, std::vector<double>> out;
  for (std::size_t i = 0; i < a.size(); ++i)
    if (std::isfinite(a[i]) && std::isfinite(b[i])) out.first.push_back(a[i]), out.second.push_back(b[i]);
  if (out.first.empty()) throw std::invalid_argument(std::string(who) + ": no finite pairs");
  return out;
}

/// @brief Wilson 95% interval for k successes in n trials.
/// @param k Successes.
/// @param n Trials.
/// @return {lower, upper}.
std::array<double, 2> wilson95(double k, double n) {
  const double z = 1.959963984540054, p = k / n, z2 = z * z;
  const double c = (p + z2 / (2 * n)) / (1 + z2 / n);
  const double h = z * std::sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / (1 + z2 / n);
  return {std::max(0.0, c - h), std::min(1.0, c + h)};
}

/// @brief Adds a lowess smooth of y on x when at least three points have distinct x.
/// @param plot Plot.
/// @param x Abscissae.
/// @param y Ordinates.
void add_smooth(RPlot& plot, const std::vector<double>& x, const std::vector<double>& y) {
  if (x.size() < 3) return;
  const auto [lo, hi] = std::ranges::minmax(x);
  if (!(hi > lo)) return;
  const auto s = lowess(x, y);
  plot.lines(s.x, s.y, "lowess", kSmooth, 2.0);
}

} // namespace

RegressionSummary regression_summary(const std::vector<double>& observed, const std::vector<double>& predicted) {
  const auto [o, p] = finite_pairs(observed, predicted, "regression_summary");
  RegressionSummary s;
  s.n              = o.size();
  const double n   = static_cast<double>(s.n);
  const double mean = std::accumulate(o.begin(), o.end(), 0.0) / n;
  double sse = 0, sst = 0;
  for (std::size_t i = 0; i < o.size(); ++i) {
    const double r = o[i] - p[i];
    sse += r * r, sst += (o[i] - mean) * (o[i] - mean), s.mae += std::abs(r) / n, s.bias += r / n;
  }
  s.rmse = std::sqrt(sse / n);
  s.r2   = sst > 0 ? 1 - sse / sst : 0.0;
  return s;
}

RPlot plot_predicted_vs_actual(const std::vector<double>& observed, const std::vector<double>& predicted,
                               const RegressionPlotOptions& options) {
  const auto [o, p] = finite_pairs(observed, predicted, "plot_predicted_vs_actual");
  auto plot = RPlot::create();
  plot.points(o, p, options.series_label, kPoint, 4.0);
  const auto [olo, ohi] = std::ranges::minmax(o);
  const auto [plo, phi] = std::ranges::minmax(p);
  double lo = std::min(olo, plo), hi = std::max(ohi, phi);
  if (!(hi > lo)) lo -= 0.5, hi += 0.5;
  const double pad = 0.04 * (hi - lo);
  plot.lines({lo - pad, hi + pad}, {lo - pad, hi + pad}, kReference, 1.2);
  plot.x_limits(lo - pad, hi + pad).y_limits(lo - pad, hi + pad);
  plot.title(options.title.empty() ? "Predicted vs Actual" : options.title)
      .x_label(options.x_label.empty() ? "Actual" : options.x_label)
      .y_label(options.y_label.empty() ? "Predicted" : options.y_label);
  if (options.summary) {
    const auto s = regression_summary(o, p);
    plot.subtitle(std::format("R² = {:.3f}, RMSE = {}", s.r2, graphics::format_value(s.rmse, 4)));
  }
  return plot;
}

RPlot plot_residuals_vs_fitted(const std::vector<double>& observed, const std::vector<double>& predicted,
                               const RegressionPlotOptions& options) {
  const auto [o, p] = finite_pairs(observed, predicted, "plot_residuals_vs_fitted");
  std::vector<double> r(o.size());
  for (std::size_t i = 0; i < o.size(); ++i) r[i] = o[i] - p[i];
  auto plot = RPlot::create();
  plot.points(p, r, options.series_label == "predictions" ? "residuals" : options.series_label, kPoint, 4.0);
  if (options.smooth) add_smooth(plot, p, r);
  plot.abline_h(0.0, kReference, 1.0);
  plot.title(options.title.empty() ? "Residuals vs Fitted" : options.title)
      .x_label(options.x_label.empty() ? "Fitted values" : options.x_label)
      .y_label(options.y_label.empty() ? "Residuals" : options.y_label);
  return plot;
}

RPlot plot_residual_distribution(const std::vector<double>& residuals, std::size_t bins) {
  std::vector<double> r;
  for (double v : residuals)
    if (std::isfinite(v)) r.push_back(v);
  if (r.size() < 2) throw std::invalid_argument("plot_residual_distribution: need at least two finite residuals");
  const double n    = static_cast<double>(r.size());
  const double mean = std::accumulate(r.begin(), r.end(), 0.0) / n;
  double m2 = 0, m3 = 0, m4 = 0;
  for (double v : r) {
    const double d = v - mean;
    m2 += d * d / n, m3 += d * d * d / n, m4 += d * d * d * d / n;
  }
  const double sd = std::sqrt(m2 * n / (n - 1));
  auto sorted = r;
  std::ranges::sort(sorted);
  const auto [lo, hi] = std::pair{sorted.front(), sorted.back()};
  if (bins == 0) {
    // Freedman–Diaconis: width 2·IQR·n^(−1/3).
    auto q = [&](double p) {
      const double h = p * (n - 1);
      const auto   k = static_cast<std::size_t>(h);
      return k + 1 < sorted.size() ? sorted[k] + (h - k) * (sorted[k + 1] - sorted[k]) : sorted.back();
    };
    const double w = 2 * (q(0.75) - q(0.25)) * std::cbrt(1.0 / n);
    bins = w > 0 && hi > lo ? std::clamp<std::size_t>(static_cast<std::size_t>(std::ceil((hi - lo) / w)), 5, 60) : 10;
  }
  const double width = hi > lo ? (hi - lo) / static_cast<double>(bins) : 1.0;
  std::vector<double> count(bins, 0.0);
  for (double v : r) count[std::min(bins - 1, static_cast<std::size_t>((v - lo) / width))] += 1;
  auto plot = RPlot::create();
  for (std::size_t b = 0; b < bins; ++b) {
    if (count[b] <= 0) continue;
    const double l = lo + width * static_cast<double>(b), top = count[b] / (n * width);
    plot.polygon({l, l + width, l + width, l}, {0, 0, top, top}, RGBA{147, 197, 253, 0.8}, true);
  }
  std::vector<double> grid;
  const double gl = lo - 0.15 * (hi - lo + sd), gh = hi + 0.15 * (hi - lo + sd);
  for (int k = 0; k <= 200; ++k) grid.push_back(gl + (gh - gl) * k / 200.0);
  const auto kde = graphics::kernel_density(r, grid);
  std::vector<double> normal;
  for (double g : grid) normal.push_back(std::exp(-0.5 * (g - mean) * (g - mean) / (sd * sd)) / (sd * std::sqrt(2 * std::numbers::pi)));
  plot.lines(grid, kde, "kernel density", RGBA{37, 99, 235}, 2.0);
  plot.lines(grid, normal, "normal fit", kSmooth, 2.0);
  plot.title("Residual distribution").x_label("Residual").y_label("Density");
  plot.subtitle(std::format("skewness {:.2f}, excess kurtosis {:.2f}", m2 > 0 ? m3 / std::pow(m2, 1.5) : 0.0,
                            m2 > 0 ? m4 / (m2 * m2) - 3 : 0.0));
  return plot;
}

RPlot plot_residuals_vs_predictor(const std::vector<double>& predictor, const std::vector<double>& residuals,
                                  const std::string& name) {
  const auto [x, r] = finite_pairs(predictor, residuals, "plot_residuals_vs_predictor");
  if (x.size() < 3) throw std::invalid_argument("plot_residuals_vs_predictor: need at least three finite pairs");
  auto plot = RPlot::create();
  plot.points(x, r, "residuals", kPoint, 3.5);
  add_smooth(plot, x, r);
  plot.abline_h(0.0, kReference, 1.0);
  plot.title("Residuals vs " + name).x_label(name).y_label("Residual");
  return plot;
}

graphics::RLayout plot_residuals_by_predictor(const std::vector<std::vector<double>>& predictors,
                                              const std::vector<std::string>& names,
                                              const std::vector<double>& residuals, std::size_t columns) {
  if (predictors.size() != names.size() || predictors.empty())
    throw std::invalid_argument("plot_residuals_by_predictor: one name per predictor");
  columns = std::clamp<std::size_t>(columns, 1, predictors.size());
  const std::size_t rows = (predictors.size() + columns - 1) / columns;
  auto fig = graphics::RLayout::create(rows, columns);
  fig.size(static_cast<int>(380 * columns), static_cast<int>(320 * rows));
  for (std::size_t k = 0; k < predictors.size(); ++k) fig.add(plot_residuals_vs_predictor(predictors[k], residuals, names[k]));
  fig.fit_panels();
  return fig;
}

RecCurve rec_curve(const std::vector<double>& observed, const std::vector<double>& predicted, bool squared) {
  const auto [o, p] = finite_pairs(observed, predicted, "rec_curve");
  std::vector<double> e(o.size());
  for (std::size_t i = 0; i < o.size(); ++i) e[i] = squared ? (o[i] - p[i]) * (o[i] - p[i]) : std::abs(o[i] - p[i]);
  std::ranges::sort(e);
  const double n = static_cast<double>(e.size());
  RecCurve c{{0.0}, {0.0}, 0.0};
  for (std::size_t i = 0; i < e.size(); ++i) {
    if (i + 1 < e.size() && e[i + 1] == e[i]) continue;
    const double acc = static_cast<double>(i + 1) / n;
    if (e[i] == 0) c.accuracy.back() = acc;
    else c.tolerance.push_back(e[i]), c.accuracy.push_back(acc);
  }
  // Area over the step curve up to the largest error = mean error.
  for (std::size_t k = 1; k < c.tolerance.size(); ++k)
    c.area_over += (c.tolerance[k] - c.tolerance[k - 1]) * (1 - c.accuracy[k - 1]);
  return c;
}

RPlot plot_rec(const std::vector<double>& observed, const std::vector<std::vector<double>>& predictions,
               const std::vector<std::string>& names, bool baseline) {
  if (!names.empty() && names.size() != predictions.size()) throw std::invalid_argument("plot_rec: one name per model");
  auto plot = RPlot::create();
  plot.title("Regression error characteristic").x_label("Absolute error tolerance").y_label("Share within tolerance");
  std::vector<std::string> labels;
  std::vector<RGBA>        colors;
  auto draw = [&](const RecCurve& c, const std::string& name, RGBA col, double w) {
    std::vector<double> sx, sy;
    for (std::size_t k = 0; k < c.tolerance.size(); ++k) {
      if (k) sx.push_back(c.tolerance[k]), sy.push_back(c.accuracy[k - 1]);
      sx.push_back(c.tolerance[k]), sy.push_back(c.accuracy[k]);
    }
    plot.lines(sx, sy, col, w);
    labels.push_back(std::format("{}: AOC {}", name, graphics::format_value(c.area_over, 4))), colors.push_back(col);
  };
  for (std::size_t m = 0; m < predictions.size(); ++m)
    draw(rec_curve(observed, predictions[m]), m < names.size() ? names[m] : std::to_string(m + 1), graphics::class_color(m), 2.0);
  if (baseline) {
    std::vector<double> o;
    for (double v : observed)
      if (std::isfinite(v)) o.push_back(v);
    const double mean = std::accumulate(o.begin(), o.end(), 0.0) / static_cast<double>(o.size());
    draw(rec_curve(o, std::vector<double>(o.size(), mean)), "mean only", kReference, 1.4);
  }
  plot.legend(labels, colors).y_limits(0, 1.02);
  return plot;
}

CoverageCurve coverage_curve(const std::vector<double>& observed, const IntervalAtLevel& intervals,
                             std::vector<double> levels) {
  if (levels.empty()) levels = {0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99};
  CoverageCurve c;
  for (double level : levels) {
    if (!(level > 0 && level < 1)) throw std::invalid_argument("coverage_curve: levels must lie in (0, 1)");
    const auto b = intervals(level);
    if (b[0].size() != observed.size() || b[1].size() != observed.size())
      throw std::invalid_argument("coverage_curve: one bound per observation");
    double inside = 0, n = 0, width = 0;
    for (std::size_t i = 0; i < observed.size(); ++i) {
      if (!std::isfinite(observed[i]) || !std::isfinite(b[0][i]) || !std::isfinite(b[1][i])) continue;
      n += 1, width += b[1][i] - b[0][i];
      inside += observed[i] >= b[0][i] && observed[i] <= b[1][i];
    }
    if (n == 0) throw std::invalid_argument("coverage_curve: no finite intervals");
    const auto w = wilson95(inside, n);
    c.nominal.push_back(level), c.observed.push_back(inside / n), c.lower.push_back(w[0]), c.upper.push_back(w[1]);
    c.mean_width.push_back(width / n);
  }
  return c;
}

IntervalAtLevel normal_intervals(std::vector<double> mean, std::vector<double> sd) {
  if (mean.size() != sd.size()) throw std::invalid_argument("normal_intervals: lengths differ");
  return [mean = std::move(mean), sd = std::move(sd)](double level) {
    const double z = random::normal_quantile(0.5 + level / 2);
    std::array<std::vector<double>, 2> b;
    for (std::size_t i = 0; i < mean.size(); ++i) b[0].push_back(mean[i] - z * sd[i]), b[1].push_back(mean[i] + z * sd[i]);
    return b;
  };
}

RPlot plot_coverage(const std::vector<CoverageCurve>& curves, const std::vector<std::string>& names) {
  if (!names.empty() && names.size() != curves.size()) throw std::invalid_argument("plot_coverage: one name per curve");
  auto plot = RPlot::create();
  plot.title("Prediction-interval coverage").x_label("Nominal coverage").y_label("Observed coverage");
  double lo = 1;
  for (const auto& c : curves)
    for (std::size_t k = 0; k < c.nominal.size(); ++k) lo = std::min({lo, c.nominal[k], c.lower[k]});
  lo = std::max(0.0, std::floor(lo * 10 - 0.5) / 10);
  plot.lines({lo, 1}, {lo, 1}, kReference, 1.2);
  std::vector<std::string> labels;
  std::vector<RGBA>        colors;
  for (std::size_t m = 0; m < curves.size(); ++m) {
    const RGBA col = graphics::class_color(m);
    plot.error_bars(curves[m].nominal, curves[m].lower, curves[m].upper, 0.008, col, 1.0);
    plot.lines(curves[m].nominal, curves[m].observed, col, 2.0).points(curves[m].nominal, curves[m].observed, col, 4.0);
    labels.push_back(m < names.size() ? names[m] : std::to_string(m + 1)), colors.push_back(col);
  }
  plot.legend(labels, colors).x_limits(lo, 1).y_limits(lo, 1);
  return plot;
}

RPlot plot_prediction_intervals(const std::vector<double>& observed, const std::vector<double>& predicted,
                                const std::vector<double>& lower, const std::vector<double>& upper) {
  const std::size_t n = observed.size();
  if (n == 0 || predicted.size() != n || lower.size() != n || upper.size() != n)
    throw std::invalid_argument("plot_prediction_intervals: four nonempty vectors of equal length required");
  std::vector<std::size_t> idx(n);
  std::iota(idx.begin(), idx.end(), 0);
  std::ranges::stable_sort(idx, [&](std::size_t a, std::size_t b) { return predicted[a] < predicted[b]; });
  std::vector<double> rank, lo, hi, fit, ix, iy, ox, oy;
  for (std::size_t k = 0; k < n; ++k) {
    const std::size_t i = idx[k];
    rank.push_back(static_cast<double>(k + 1)), lo.push_back(lower[i]), hi.push_back(upper[i]), fit.push_back(predicted[i]);
    (observed[i] >= lower[i] && observed[i] <= upper[i] ? ix : ox).push_back(static_cast<double>(k + 1));
    (observed[i] >= lower[i] && observed[i] <= upper[i] ? iy : oy).push_back(observed[i]);
  }
  auto plot = RPlot::create();
  plot.segments(rank, lo, rank, hi, RGBA{147, 197, 253}, n > 120 ? 1.0 : 2.0);
  plot.lines(rank, fit, RGBA{30, 64, 175}, 1.5);
  if (!ix.empty()) plot.points(ix, iy, "inside", RGBA{17, 24, 39}, 3.0);
  if (!ox.empty()) plot.points(ox, oy, "outside", RGBA{220, 38, 38}, 4.5);
  plot.title("Prediction intervals").x_label("Observations ordered by prediction").y_label("Response");
  plot.subtitle(std::format("{} of {} inside ({:.1f}%)", ix.size(), n, 100.0 * static_cast<double>(ix.size()) / static_cast<double>(n)));
  return plot;
}

RPlot plot_fit_bands(const std::vector<double>& x, const std::vector<double>& y, const FitBands& bands,
                     const std::string& x_name, const std::string& y_name) {
  if (x.size() != y.size()) throw std::invalid_argument("plot_fit_bands: x and y differ in length");
  const std::size_t g = bands.x.size();
  if (g < 2 || bands.fit.size() != g) throw std::invalid_argument("plot_fit_bands: need a fit on at least two grid points");
  for (std::size_t k = 1; k < g; ++k)
    if (!(bands.x[k] > bands.x[k - 1])) throw std::invalid_argument("plot_fit_bands: grid must increase");
  auto check = [&](const std::vector<double>& a, const std::vector<double>& b) {
    if (a.size() != b.size() || (!a.empty() && a.size() != g)) throw std::invalid_argument("plot_fit_bands: band length differs from grid");
    return !a.empty();
  };
  const bool has_pred = check(bands.prediction_lower, bands.prediction_upper);
  const bool has_conf = check(bands.confidence_lower, bands.confidence_upper);
  auto plot = RPlot::create();
  std::vector<std::string> labels;
  std::vector<RGBA>        colors;
  if (has_pred) {
    plot.ribbon(bands.x, bands.prediction_lower, bands.prediction_upper, RGBA{191, 219, 254, 0.6});
    labels.push_back("prediction band"), colors.push_back(RGBA{191, 219, 254});
  }
  if (has_conf) {
    plot.ribbon(bands.x, bands.confidence_lower, bands.confidence_upper, RGBA{59, 130, 246, 0.45});
    labels.push_back("confidence band"), colors.push_back(RGBA{59, 130, 246});
  }
  plot.points(x, y, RGBA{17, 24, 39, 0.75}, 3.5);
  plot.lines(bands.x, bands.fit, RGBA{30, 64, 175}, 2.5);
  labels.push_back("fit"), colors.push_back(RGBA{30, 64, 175});
  plot.legend(labels, colors).title("Fitted curve").x_label(x_name).y_label(y_name);
  if (has_pred) {
    std::size_t inside = 0, used = 0;
    for (std::size_t i = 0; i < x.size(); ++i) {
      if (x[i] < bands.x.front() || x[i] > bands.x.back() || !std::isfinite(y[i])) continue;
      const auto k  = static_cast<std::size_t>(std::upper_bound(bands.x.begin(), bands.x.end(), x[i]) - bands.x.begin());
      const auto k1 = std::min(std::max<std::size_t>(k, 1), g - 1);
      const double t = (x[i] - bands.x[k1 - 1]) / (bands.x[k1] - bands.x[k1 - 1]);
      const double l = bands.prediction_lower[k1 - 1] + t * (bands.prediction_lower[k1] - bands.prediction_lower[k1 - 1]);
      const double u = bands.prediction_upper[k1 - 1] + t * (bands.prediction_upper[k1] - bands.prediction_upper[k1 - 1]);
      ++used, inside += y[i] >= l && y[i] <= u;
    }
    plot.subtitle(std::format("{} of {} observations inside the prediction band", inside, used));
  }
  return plot;
}

RPlot plot_fitted_surface(const std::function<double(double, double)>& fit, const std::array<double, 4>& box,
                          const std::vector<double>& x, const std::vector<double>& y, const std::vector<double>& z,
                          std::size_t resolution) {
  if (x.size() != y.size() || x.size() != z.size()) throw std::invalid_argument("plot_fitted_surface: lengths differ");
  if (!(box[1] > box[0] && box[3] > box[2])) throw std::invalid_argument("plot_fitted_surface: box must be increasing");
  const std::size_t n = std::max<std::size_t>(resolution, 4);
  std::vector<double> gx(n), gy(n);
  for (std::size_t k = 0; k < n; ++k) {
    gx[k] = box[0] + (box[1] - box[0]) * static_cast<double>(k) / static_cast<double>(n - 1);
    gy[k] = box[2] + (box[3] - box[2]) * static_cast<double>(k) / static_cast<double>(n - 1);
  }
  std::vector<std::vector<double>> grid(n, std::vector<double>(n));
  std::vector<double> all;
  for (std::size_t i = 0; i < n; ++i)
    for (std::size_t j = 0; j < n; ++j) all.push_back(grid[i][j] = fit(gx[i], gy[j]));
  all.insert(all.end(), z.begin(), z.end());
  const auto scale = graphics::ColorScale::fit(all, graphics::viridis_colors(256));
  const auto ticks = graphics::pretty_ticks(scale.low, scale.high, 14);
  std::vector<double> levels{scale.low};
  for (double t : ticks)
    if (t > scale.low && t < scale.high) levels.push_back(t);
  levels.push_back(scale.high);
  auto plot = RPlot::create();
  graphics::add_filled_contours(plot, gx, gy, grid,
                                {.levels = levels, .scale = scale, .draw_lines = true, .line_color = RGBA{255, 255, 255, 0.5},
                                 .color_bar = true, .color_bar_label = "response"});
  std::vector<RGBA> fill;
  for (double v : z) fill.push_back(scale(v));
  if (!x.empty()) {
    plot.points(x, y, RGBA{17, 24, 39}, 6.0);
    plot.points_colored(x, y, fill, 4.5);
  }
  plot.title("Fitted surface");
  return plot;
}

} // namespace datamunge::stats
