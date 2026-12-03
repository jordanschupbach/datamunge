/// @file chart_layers.cpp
/// @brief Reusable statistical and geometric chart layers for RPlot: thin wrappers over the C
///        chart verbs (chart_layers.h), writing into the plot through detail::Builder.

#include <datamunge/plot/plot.hpp>
#include <datamunge/plot/chart_layers.h>

#include "detail/builder.hpp"

#include <cstddef>
#include <string>
#include <utility>
#include <vector>

namespace datamunge::graphics {
namespace {

using detail::c;

/// @brief C text view of a string (no copy).
inline datamunge_text ctext(const std::string& s) noexcept { return base::text(s); }

} // namespace

RPlot& RPlot::steps(const std::vector<double>& x, const std::vector<double>& y,
                    std::string label, RGBA color, double stroke_width) {
  detail::Builder b(*this);
  base::check(datamunge_plot_steps(b.c(), x.data(), x.size(), y.data(), y.size(), ctext(label), c(color), stroke_width));
  return *this;
}

RPlot& RPlot::stems(const std::vector<double>& x, const std::vector<double>& y,
                    double baseline, RGBA color, double stroke_width) {
  detail::Builder b(*this);
  base::check(datamunge_plot_stems(b.c(), x.data(), x.size(), y.data(), y.size(), baseline, c(color), stroke_width));
  return *this;
}

RPlot& RPlot::lollipop(const std::vector<double>& x, const std::vector<double>& y,
                       double baseline, RGBA color, double marker_size) {
  detail::Builder b(*this);
  base::check(datamunge_plot_lollipop(b.c(), x.data(), x.size(), y.data(), y.size(), baseline, c(color), marker_size));
  return *this;
}

RPlot& RPlot::area(const std::vector<double>& x, const std::vector<double>& y,
                   double baseline, RGBA color) {
  detail::Builder b(*this);
  base::check(datamunge_plot_area(b.c(), x.data(), x.size(), y.data(), y.size(), baseline, c(color)));
  return *this;
}

RPlot& RPlot::ribbon(const std::vector<double>& x, const std::vector<double>& lower,
                     const std::vector<double>& upper, RGBA color) {
  // The C outline fills vectors that the polygon layer then adopts (no copy of the 2n vertices).
  std::vector<double> px(2 * x.size()), py(2 * x.size());
  base::check(datamunge_plot_ribbon_outline(x.data(), x.size(), lower.data(), lower.size(), upper.data(),
                                            upper.size(), px.data(), py.data()));
  detail::Builder b(*this);
  b.adopt(px).adopt(py);
  base::check(datamunge_plot_polygon(b.c(), px.data(), px.size(), py.data(), py.size(), c(color), true));
  return *this;
}

RPlot& RPlot::error_bars(const std::vector<double>& x, const std::vector<double>& lower,
                         const std::vector<double>& upper, double cap_width, RGBA color,
                         double stroke_width) {
  detail::Builder b(*this);
  base::check(datamunge_plot_error_bars(b.c(), x.data(), x.size(), lower.data(), lower.size(), upper.data(),
                                        upper.size(), cap_width, c(color), stroke_width));
  return *this;
}

RPlot& RPlot::rectangles(const std::vector<double>& left, const std::vector<double>& bottom,
                          const std::vector<double>& right, const std::vector<double>& top,
                          std::string label, RGBA color) {
  detail::Builder b(*this);
  b.adopt(label);
  base::check(datamunge_plot_rectangles(b.c(), left.data(), left.size(), bottom.data(), bottom.size(), right.data(),
                                        right.size(), top.data(), top.size(), ctext(label), c(color)));
  return *this;
}

RPlot& RPlot::horizontal_bars(const std::vector<double>& positions, const std::vector<double>& values,
                              std::string label, RGBA color, double bar_height) {
  detail::Builder b(*this);
  b.adopt(label);
  base::check(datamunge_plot_horizontal_bars(b.c(), positions.data(), positions.size(), values.data(), values.size(),
                                             ctext(label), c(color), bar_height));
  return *this;
}

RPlot& RPlot::grouped_bars(const std::vector<double>& x, const std::vector<std::vector<double>>& values,
                           const std::vector<std::string>& labels, const std::vector<RGBA>& colors,
                           double group_width) {
  const auto rows = detail::rows(values);
  const detail::TextArray l(labels);
  detail::Builder b(*this);
  base::check(datamunge_plot_grouped_bars(b.c(), x.data(), x.size(), rows.data(), rows.size(), l.data(), l.size(),
                                          c(colors), colors.size(), group_width));
  return *this;
}

RPlot& RPlot::stacked_bars(const std::vector<double>& x, const std::vector<std::vector<double>>& values,
                           const std::vector<std::string>& labels, const std::vector<RGBA>& colors,
                           double bar_width) {
  const auto rows = detail::rows(values);
  const detail::TextArray l(labels);
  detail::Builder b(*this);
  base::check(datamunge_plot_stacked_bars(b.c(), x.data(), x.size(), rows.data(), rows.size(), l.data(), l.size(),
                                          c(colors), colors.size(), bar_width));
  return *this;
}

RPlot& RPlot::waterfall(const std::vector<double>& x, const std::vector<double>& changes,
                         double bar_width, RGBA increase, RGBA decrease) {
  detail::Builder b(*this);
  base::check(datamunge_plot_waterfall(b.c(), x.data(), x.size(), changes.data(), changes.size(), bar_width,
                                       c(increase), c(decrease)));
  return *this;
}

RPlot& RPlot::ecdf(std::vector<double> sample, std::string label, RGBA color, double stroke_width) {
  detail::Builder b(*this);
  b.adopt(label);
  base::check(datamunge_plot_ecdf(b.c(), sample.data(), sample.size(), ctext(label), c(color), stroke_width));
  return *this;
}

RPlot& RPlot::rug(const std::vector<double>& x, double bottom, double top, RGBA color) {
  detail::Builder b(*this);
  base::check(datamunge_plot_rug(b.c(), x.data(), x.size(), bottom, top, c(color)));
  return *this;
}

RPlot& RPlot::bubbles(const std::vector<double>& x, const std::vector<double>& y,
                      const std::vector<double>& radii, std::string label, RGBA color) {
  detail::Builder b(*this);
  b.adopt(label);
  base::check(datamunge_plot_bubbles(b.c(), x.data(), x.size(), y.data(), y.size(), radii.data(), radii.size(),
                                     ctext(label), c(color)));
  return *this;
}

RPlot& RPlot::arrows(const std::vector<double>& x, const std::vector<double>& y,
                     const std::vector<double>& dx, const std::vector<double>& dy,
                     double head_fraction, RGBA color, double stroke_width) {
  detail::Builder b(*this);
  base::check(datamunge_plot_arrows(b.c(), x.data(), x.size(), y.data(), y.size(), dx.data(), dx.size(), dy.data(),
                                    dy.size(), head_fraction, c(color), stroke_width));
  return *this;
}

RPlot& RPlot::contour(const std::vector<double>& x, const std::vector<double>& y,
                      const std::vector<std::vector<double>>& z, double level,
                      RGBA color, double stroke_width) {
  const auto rows = detail::rows(z);
  detail::Builder b(*this);
  base::check(datamunge_plot_contour(b.c(), x.data(), x.size(), y.data(), y.size(), rows.data(), rows.size(), level,
                                     c(color), stroke_width));
  return *this;
}

RPlot& RPlot::candlesticks(const std::vector<double>& x, const std::vector<double>& open,
                           const std::vector<double>& high, const std::vector<double>& low,
                           const std::vector<double>& close, double width, RGBA rising, RGBA falling) {
  detail::Builder b(*this);
  base::check(datamunge_plot_candlesticks(b.c(), x.data(), x.size(), open.data(), open.size(), high.data(), high.size(),
                                          low.data(), low.size(), close.data(), close.size(), width, c(rising),
                                          c(falling)));
  return *this;
}

RPlot& RPlot::ohlc(const std::vector<double>& x, const std::vector<double>& open,
                   const std::vector<double>& high, const std::vector<double>& low,
                   const std::vector<double>& close, double width, RGBA rising, RGBA falling) {
  detail::Builder b(*this);
  base::check(datamunge_plot_ohlc(b.c(), x.data(), x.size(), open.data(), open.size(), high.data(), high.size(),
                                  low.data(), low.size(), close.data(), close.size(), width, c(rising), c(falling)));
  return *this;
}

RPlot& RPlot::dumbbell(const std::vector<double>& positions, const std::vector<double>& start,
                       const std::vector<double>& end, RGBA first, RGBA second) {
  detail::Builder b(*this);
  base::check(datamunge_plot_dumbbell(b.c(), positions.data(), positions.size(), start.data(), start.size(), end.data(),
                                      end.size(), c(first), c(second)));
  return *this;
}

RPlot& RPlot::dot_stack(std::vector<double> sample, RGBA color, double marker_size) {
  detail::Builder b(*this);
  base::check(datamunge_plot_dot_stack(b.c(), sample.data(), sample.size(), c(color), marker_size));
  return *this;
}

RPlot& RPlot::population_pyramid(const std::vector<double>& positions, const std::vector<double>& left,
                                 const std::vector<double>& right, std::string left_label,
                                 std::string right_label, double bar_height) {
  detail::Builder b(*this);
  base::check(datamunge_plot_population_pyramid(b.c(), positions.data(), positions.size(), left.data(), left.size(),
                                                right.data(), right.size(), ctext(left_label), ctext(right_label),
                                                bar_height));
  return *this;
}

RPlot& RPlot::frequency_polygon(const std::vector<double>& sample, std::size_t bins, RGBA color) {
  detail::Builder b(*this);
  base::check(datamunge_plot_frequency_polygon(b.c(), sample.data(), sample.size(), bins, c(color)));
  return *this;
}

RPlot& RPlot::qqplot(std::vector<double> x, std::vector<double> y, RGBA color) {
  detail::Builder b(*this);
  base::check(datamunge_plot_qqplot(b.c(), x.data(), x.size(), y.data(), y.size(), c(color)));
  return *this;
}

RPlot& RPlot::bland_altman(const std::vector<double>& first, const std::vector<double>& second, RGBA color) {
  detail::Builder b(*this);
  base::check(datamunge_plot_bland_altman(b.c(), first.data(), first.size(), second.data(), second.size(), c(color)));
  return *this;
}

RPlot& RPlot::autocorrelation(const std::vector<double>& sample, std::size_t max_lag, bool partial, RGBA color) {
  detail::Builder b(*this);
  base::check(datamunge_plot_autocorrelation(b.c(), sample.data(), sample.size(), max_lag, partial, c(color)));
  return *this;
}

RPlot& RPlot::forest(const std::vector<double>& positions, const std::vector<double>& estimate,
                     const std::vector<double>& lower, const std::vector<double>& upper, RGBA color) {
  detail::Builder b(*this);
  base::check(datamunge_plot_forest(b.c(), positions.data(), positions.size(), estimate.data(), estimate.size(),
                                    lower.data(), lower.size(), upper.data(), upper.size(), c(color)));
  return *this;
}

RPlot& RPlot::pareto(const std::vector<double>& counts, const std::vector<std::string>& labels, RGBA color) {
  const detail::TextArray l(labels);
  detail::Builder b(*this);
  base::check(datamunge_plot_pareto(b.c(), counts.data(), counts.size(), l.data(), l.size(), c(color)));
  return *this;
}

RPlot& RPlot::stacked_area(const std::vector<double>& x, const std::vector<std::vector<double>>& values,
                            const std::vector<RGBA>& colors) {
  const auto rows = detail::rows(values);
  detail::Builder b(*this);
  base::check(datamunge_plot_stacked_area(b.c(), x.data(), x.size(), rows.data(), rows.size(), c(colors),
                                          colors.size()));
  return *this;
}

RPlot& RPlot::parallel_coordinates(const std::vector<std::vector<double>>& rows,
                                    const std::vector<std::string>& labels, RGBA color) {
  const auto r = detail::rows(rows);
  const detail::TextArray l(labels);
  detail::Builder b(*this);
  base::check(datamunge_plot_parallel_coordinates(b.c(), r.data(), r.size(), l.data(), l.size(), c(color)));
  return *this;
}

RPlot& RPlot::ternary(const std::vector<std::vector<double>>& values,
                       const std::vector<std::string>& labels, RGBA color) {
  const auto rows = detail::rows(values);
  const detail::TextArray l(labels);
  detail::Builder b(*this);
  base::check(datamunge_plot_ternary(b.c(), rows.data(), rows.size(), l.data(), l.size(), c(color)));
  return *this;
}

RPlot& RPlot::wireframe(const std::vector<double>& x, const std::vector<double>& y,
                         const std::vector<std::vector<double>>& z, RGBA color) {
  const auto rows = detail::rows(z);
  detail::Builder b(*this);
  base::check(
      datamunge_plot_wireframe(b.c(), x.data(), x.size(), y.data(), y.size(), rows.data(), rows.size(), c(color)));
  return *this;
}

RPlot& RPlot::treemap(const std::vector<double>& weights, const std::vector<std::string>& labels,
                      const std::vector<RGBA>& colors) {
  const detail::TextArray l(labels);
  detail::Builder b(*this);
  base::check(datamunge_plot_treemap(b.c(), weights.data(), weights.size(), l.data(), l.size(), c(colors),
                                     colors.size()));
  return *this;
}

RPlot& RPlot::arc_diagram(const std::vector<double>& positions, const std::vector<std::size_t>& from,
                           const std::vector<std::size_t>& to, RGBA color) {
  detail::Builder b(*this);
  base::check(datamunge_plot_arc_diagram(b.c(), positions.data(), positions.size(), from.data(), from.size(),
                                         to.data(), to.size(), c(color)));
  return *this;
}

RPlot& RPlot::choropleth(const std::vector<std::vector<double>>& x,
                          const std::vector<std::vector<double>>& y,
                          const std::vector<double>& values, std::vector<RGBA> palette) {
  const auto rx = detail::rows(x);
  const auto ry = detail::rows(y);
  detail::Builder b(*this);
  base::check(datamunge_plot_choropleth(b.c(), rx.data(), rx.size(), ry.data(), ry.size(), values.data(), values.size(),
                                        c(palette), palette.size()));
  return *this;
}

RPlot& RPlot::radar(const std::vector<double>& values, const std::vector<std::string>& labels,
                     RGBA color) {
  const detail::TextArray l(labels);
  detail::Builder b(*this);
  base::check(datamunge_plot_radar(b.c(), values.data(), values.size(), l.data(), l.size(), c(color)));
  return *this;
}

} // namespace datamunge::graphics
