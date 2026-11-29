/// @file interval_layers.cpp
/// @brief Fan charts, interval plots, step ribbons, rootograms and small multiples.

#include <datamunge/plot/heatmap.hpp>
#include <datamunge/plot/interval_layers.hpp>

#include <algorithm>
#include <cmath>
#include <format>
#include <numeric>
#include <stdexcept>

namespace datamunge::graphics {
namespace {

/// @brief Throws unless every vector has the size of @p n.
/// @param n Expected size.
/// @param vs Vectors to check.
/// @param who Function name for the message.
/// @throws std::invalid_argument On a mismatch.
void require_sizes(std::size_t n, std::initializer_list<const std::vector<double>*> vs, const char* who) {
  for (const auto* v : vs)
    if (v->size() != n) throw std::invalid_argument(std::string(who) + ": vectors must have matching sizes");
}

/// @brief Throws unless @p x is strictly increasing.
/// @param x Positions.
/// @param who Function name for the message.
/// @throws std::invalid_argument If x does not increase.
void require_increasing(const std::vector<double>& x, const char* who) {
  for (std::size_t i = 1; i < x.size(); ++i)
    if (!(x[i] > x[i - 1])) throw std::invalid_argument(std::string(who) + ": x must increase");
}

} // namespace

RPlot& add_fan(RPlot& plot, const std::vector<double>& x, const std::vector<double>& center, std::vector<FanBand> bands,
               RGBA color) {
  if (x.size() < 2) throw std::invalid_argument("add_fan: need at least 2 positions");
  require_sizes(x.size(), {&center}, "add_fan");
  require_increasing(x, "add_fan");
  for (const auto& b : bands) {
    require_sizes(x.size(), {&b.lower, &b.upper}, "add_fan");
    for (std::size_t i = 0; i < x.size(); ++i)
      if (b.lower[i] > b.upper[i]) throw std::invalid_argument("add_fan: band lower bound above upper bound");
  }
  std::ranges::sort(bands, std::greater<>{}, &FanBand::level);
  const std::size_t n = bands.size();
  std::vector<std::string> names;
  std::vector<RGBA>        swatches;
  for (std::size_t k = 0; k < n; ++k) {
    std::vector<double> px = x, py = bands[k].upper;
    for (std::size_t i = x.size(); i-- > 0;) px.push_back(x[i]), py.push_back(bands[k].lower[i]);
    const double alpha = 0.18 + 0.32 * static_cast<double>(k) / std::max<double>(1.0, static_cast<double>(n));
    plot.polygon(px, py, RGBA{color.r, color.g, color.b, alpha}, true);
    names.push_back(std::format("{:g}%", 100.0 * bands[k].level));
    swatches.push_back(RGBA{color.r, color.g, color.b, alpha});
  }
  plot.lines(x, center, color, 2.0);
  if (!names.empty()) plot.legend(names, swatches);
  return plot;
}

std::vector<std::size_t> interval_order(const std::vector<double>& estimate, bool sort) {
  std::vector<std::size_t> order(estimate.size());
  std::iota(order.begin(), order.end(), 0);
  if (sort) std::ranges::stable_sort(order, {}, [&](std::size_t i) { return estimate[i]; });
  return order;
}

RPlot interval_plot(const std::vector<double>& estimate, const std::vector<double>& lower, const std::vector<double>& upper,
                    const IntervalPlotOptions& options) {
  const std::size_t n = estimate.size();
  if (n == 0) throw std::invalid_argument("interval_plot: need at least one estimate");
  require_sizes(n, {&lower, &upper}, "interval_plot");
  const bool inner = !options.inner_lower.empty() || !options.inner_upper.empty();
  if (inner) require_sizes(n, {&options.inner_lower, &options.inner_upper}, "interval_plot");
  if (!options.labels.empty() && options.labels.size() != n) throw std::invalid_argument("interval_plot: one label per estimate");
  if (!options.point_colors.empty() && options.point_colors.size() != n)
    throw std::invalid_argument("interval_plot: one colour per estimate");
  for (std::size_t i = 0; i < n; ++i) {
    if (lower[i] > estimate[i] || upper[i] < estimate[i] ||
        (inner && (options.inner_lower[i] > estimate[i] || options.inner_upper[i] < estimate[i])))
      throw std::invalid_argument("interval_plot: bounds must enclose their estimate");
  }
  const auto order = interval_order(estimate, options.sort);
  auto       plot  = RPlot::create();
  plot.title("").x_label("estimate").y_label("");
  if (!std::isnan(options.reference)) plot.abline_v(options.reference, RGBA{148, 163, 184}, 1.0);
  std::vector<double> x0, x1, y, ix0, ix1, px, py;
  std::vector<RGBA>   pc;
  std::vector<std::string> names;
  for (std::size_t r = 0; r < n; ++r) {
    const std::size_t i = order[r];
    const double      yy = static_cast<double>(r);
    x0.push_back(lower[i]), x1.push_back(upper[i]), y.push_back(yy);
    if (inner) ix0.push_back(options.inner_lower[i]), ix1.push_back(options.inner_upper[i]);
    px.push_back(estimate[i]), py.push_back(yy);
    pc.push_back(options.point_colors.empty() ? options.color : options.point_colors[i]);
    names.push_back(options.labels.empty() ? std::to_string(i + 1) : options.labels[i]);
  }
  plot.segments(x0, y, x1, y, options.color, 1.5);
  if (inner) plot.segments(ix0, y, ix1, y, options.color, 4.5);
  plot.points_colored(px, py, pc, 4.5);
  std::vector<double> pos(n);
  std::iota(pos.begin(), pos.end(), 0.0);
  plot.y_ticks(pos, names).y_limits(-0.7, static_cast<double>(n) - 0.3);
  return plot;
}

RPlot& add_step_ribbon(RPlot& plot, const std::vector<double>& x, const std::vector<double>& lower,
                       const std::vector<double>& upper, double x_end, RGBA color) {
  if (x.empty()) throw std::invalid_argument("add_step_ribbon: need at least one step");
  require_sizes(x.size(), {&lower, &upper}, "add_step_ribbon");
  require_increasing(x, "add_step_ribbon");
  for (std::size_t i = 0; i < x.size(); ++i)
    if (lower[i] > upper[i]) throw std::invalid_argument("add_step_ribbon: lower above upper");
  if (std::isnan(x_end)) x_end = x.size() > 1 ? x.back() + (x.back() - x[x.size() - 2]) : x.back() + 1.0;
  if (!(x_end > x.back())) throw std::invalid_argument("add_step_ribbon: x_end must exceed the last step");
  std::vector<double> px, py;
  for (std::size_t i = 0; i < x.size(); ++i) {
    const double right = i + 1 < x.size() ? x[i + 1] : x_end;
    px.push_back(x[i]), py.push_back(upper[i]), px.push_back(right), py.push_back(upper[i]);
  }
  for (std::size_t i = x.size(); i-- > 0;) {
    const double right = i + 1 < x.size() ? x[i + 1] : x_end;
    px.push_back(right), py.push_back(lower[i]), px.push_back(x[i]), py.push_back(lower[i]);
  }
  plot.polygon(px, py, color, true);
  return plot;
}

RPlot rootogram(const std::vector<double>& counts, const std::vector<double>& observed, const std::vector<double>& expected,
                RootogramStyle style) {
  if (counts.empty()) throw std::invalid_argument("rootogram: need at least one count");
  require_sizes(counts.size(), {&observed, &expected}, "rootogram");
  require_increasing(counts, "rootogram");
  for (std::size_t k = 0; k < counts.size(); ++k)
    if (observed[k] < 0 || expected[k] < 0) throw std::invalid_argument("rootogram: frequencies must be nonnegative");
  auto plot = RPlot::create();
  plot.title("Rootogram").x_label("count").y_label("sqrt(Frequency)");
  const double width = counts.size() > 1 ? 0.8 * (counts[1] - counts[0]) : 0.8;
  std::vector<double> left, bottom, right, top, se;
  for (std::size_t k = 0; k < counts.size(); ++k) {
    const double so = std::sqrt(observed[k]), sx = std::sqrt(expected[k]);
    se.push_back(sx);
    double lo = 0, hi = so;
    if (style == RootogramStyle::hanging) lo = sx - so, hi = sx;
    if (style == RootogramStyle::suspended) lo = 0, hi = sx - so;
    left.push_back(counts[k] - width / 2), right.push_back(counts[k] + width / 2);
    bottom.push_back(std::min(lo, hi)), top.push_back(std::max(lo, hi));
  }
  for (std::size_t k = 0; k < counts.size(); ++k) {
    plot.polygon({left[k], right[k], right[k], left[k]}, {bottom[k], bottom[k], top[k], top[k]}, RGBA{148, 163, 184}, true);
  }
  plot.abline_h(0.0, RGBA{55, 65, 81}, 1.0);
  if (style != RootogramStyle::suspended) {
    plot.lines(counts, se, RGBA{220, 38, 38}, 2.0);
    plot.points(counts, se, RGBA{220, 38, 38}, 3.0);
  }
  return plot;
}

RLayout small_multiples(const std::vector<std::string>& levels, const std::function<void(RPlot&, std::size_t)>& draw,
                        const SmallMultipleOptions& options) {
  if (levels.empty()) throw std::invalid_argument("small_multiples: need at least one level");
  std::vector<RPlot> panels;
  double x0 = std::numeric_limits<double>::infinity(), x1 = -x0, y0 = x0, y1 = -x0;
  for (std::size_t k = 0; k < levels.size(); ++k) {
    auto p = RPlot::create();
    p.title(levels[k]);
    draw(p, k);
    const auto b = data_bounds(p);
    if (!std::isnan(b[0])) x0 = std::min(x0, b[0]), x1 = std::max(x1, b[1]);
    if (!std::isnan(b[2])) y0 = std::min(y0, b[2]), y1 = std::max(y1, b[3]);
    panels.push_back(std::move(p));
  }
  const double px = x1 > x0 ? 0.05 * (x1 - x0) : 0.5, py = y1 > y0 ? 0.05 * (y1 - y0) : 0.5;
  const std::size_t cols = options.columns ? options.columns
                                           : static_cast<std::size_t>(std::ceil(std::sqrt(static_cast<double>(levels.size()))));
  const std::size_t rows = (levels.size() + cols - 1) / cols;
  auto              fig  = RLayout::create(rows, cols);
  fig.size(cols * options.panel_width, rows * options.panel_height + (options.title.empty() ? 0 : RLayout::title_band_px));
  if (!options.title.empty()) fig.title(options.title);
  for (auto& p : panels) {
    if (options.share_x && x0 <= x1) p.x_limits(x0 - px, x1 + px);
    if (options.share_y && y0 <= y1) p.y_limits(y0 - py, y1 + py);
    fig.add(p);
  }
  fig.fit_panels();
  return fig;
}

RLayout small_multiples(const std::vector<double>& x, const std::vector<double>& y, const std::vector<std::string>& group,
                        const SmallMultipleOptions& options) {
  if (x.empty() || x.size() != y.size() || x.size() != group.size())
    throw std::invalid_argument("small_multiples: x, y and group must be nonempty and equally long");
  std::vector<std::string> levels;
  for (const auto& g : group)
    if (std::ranges::find(levels, g) == levels.end()) levels.push_back(g);
  return small_multiples(levels, [&](RPlot& p, std::size_t k) {
    std::vector<double> px, py;
    for (std::size_t i = 0; i < x.size(); ++i)
      if (group[i] == levels[k]) px.push_back(x[i]), py.push_back(y[i]);
    p.points(px, py, RGBA{37, 99, 235}, 3.0);
  }, options);
}

} // namespace datamunge::graphics
