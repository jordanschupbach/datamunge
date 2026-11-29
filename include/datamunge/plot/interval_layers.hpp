#pragma once

/// @file interval_layers.hpp
/// @brief Uncertainty and count layers shared by forecasts, survival curves, coefficient tables
///        and count-model checks: fan charts, interval (caterpillar) plots, step-function
///        ribbons, rootograms and small multiples with shared axes.

#include <datamunge/plot/plot.hpp>

#include <cstddef>
#include <functional>
#include <string>
#include <vector>

namespace datamunge::graphics {

/// @brief One prediction band of a fan chart.
/// @par Example
/// @code
/// dm::graphics::FanBand b{.level = 0.8, .lower = {0, 1}, .upper = {2, 3}};
/// std::println("{}", b.level); // 0.8
/// @endcode
struct FanBand {
  double level{0.95};         ///< Nominal coverage, used for the legend and shading order.
  std::vector<double> lower;  ///< Lower bound at each x.
  std::vector<double> upper;  ///< Upper bound at each x.
};

/// @brief Draws nested prediction bands around a central line (a fan chart, like the Bank of
///        England's inflation fan and forecast's `autoplot()` bands).
///
/// Bands are drawn from the widest coverage to the narrowest, each a shade of @p color that
/// darkens as coverage falls, and the centre line is drawn last. The plot's legend is replaced
/// by one row per band, such as "80%".
/// @param plot Plot to draw on.
/// @param x Increasing positions (at least 2).
/// @param center Central value at each x.
/// @param bands Bands, any order; each bound vector must match x.
/// @param color Base colour.
/// @return @p plot, for chaining.
/// @throws std::invalid_argument If sizes mismatch, x does not increase, or a band has lower > upper.
/// @par Example
/// @code
/// auto plt = dm::graphics::RPlot::create();
/// dm::graphics::add_fan(plt, {0, 1, 2}, {1, 2, 3},
///                       {{.level = 0.95, .lower = {0, 0, 0}, .upper = {2, 4, 6}},
///                        {.level = 0.5, .lower = {0.5, 1.5, 2.5}, .upper = {1.5, 2.5, 3.5}}});
/// std::println("{} {}", plt.series().size(), plt.legend_entries()[0].label); // 3 95%
/// @endcode
/// @par References
/// - E. Britton, P. Fisher and J. Whitley (1998). "The Inflation Report projections: understanding
///   the fan chart". Bank of England Quarterly Bulletin 38(1), 30-37.
RPlot& add_fan(RPlot& plot, const std::vector<double>& x, const std::vector<double>& center,
               std::vector<FanBand> bands, RGBA color = {37, 99, 235});

/// @brief Options for interval_plot().
/// @par Example
/// @code
/// dm::graphics::IntervalPlotOptions o{.sort = true, .reference = 0.0};
/// std::println("{}", o.sort); // true
/// @endcode
struct IntervalPlotOptions {
  std::vector<std::string> labels;  ///< One label per estimate; empty numbers them.
  std::vector<double> inner_lower;  ///< Optional inner interval (e.g. 50%); empty for none.
  std::vector<double> inner_upper;  ///< Optional inner interval upper bounds.
  bool sort{false};                 ///< Sort rows by estimate (smallest at the bottom).
  double reference{std::numeric_limits<double>::quiet_NaN()}; ///< Vertical reference line; NaN for none.
  RGBA color{37, 99, 235};          ///< Point and interval colour.
  std::vector<RGBA> point_colors;   ///< Optional per-row colours (in input order).
};

/// @brief Order in which interval_plot() stacks rows from the bottom (input order or sorted).
/// @param estimate Point estimates.
/// @param sort Sort by estimate (stable, ascending) when true.
/// @return Row index at each vertical position 0, 1, ….
/// @par Example
/// @code
/// const auto o = dm::graphics::interval_order({3, 1, 2}, true);
/// std::println("{} {} {}", o[0], o[1], o[2]); // 1 2 0
/// @endcode
std::vector<std::size_t> interval_order(const std::vector<double>& estimate, bool sort);

/// @brief Draws point estimates with one or two nested intervals, one row per estimate (a
///        caterpillar or dot-and-whisker plot; more general than RPlot::forest()).
///
/// Row r (from the bottom) shows estimate[order[r]] with order = interval_order(); the outer
/// interval is a thin line, the inner one a thick line, and labels become y tick labels.
/// @param estimate Point estimates.
/// @param lower Outer lower bounds.
/// @param upper Outer upper bounds.
/// @param options Labels, inner interval, sorting, reference line and colours.
/// @return The plot.
/// @throws std::invalid_argument If sizes mismatch or a bound is on the wrong side of its estimate.
/// @par Example
/// @code
/// const auto plt = dm::graphics::interval_plot({0.5, -0.2}, {0.1, -0.6}, {0.9, 0.2},
///                                              {.labels = {"a", "b"}, .reference = 0});
/// std::println("{}", plt.reference_lines().size()); // 1
/// @endcode
/// @par References
/// - A. Gelman, C. Pasarica and R. Dodhia (2002). "Let's Practice What We Preach: Turning Tables
///   into Graphs". The American Statistician 56(2), 121-130. doi:10.1198/000313002317572790
RPlot interval_plot(const std::vector<double>& estimate, const std::vector<double>& lower,
                    const std::vector<double>& upper, const IntervalPlotOptions& options = {});

/// @brief Draws a band around a right-continuous step function: on [x[i], x[i+1]) the band spans
///        [lower[i], upper[i]], and the last step extends to @p x_end (survival-curve bands).
/// @param plot Plot to draw on.
/// @param x Increasing step positions.
/// @param lower Lower bound after each step.
/// @param upper Upper bound after each step.
/// @param x_end Right end of the last step; NaN repeats the last spacing (or 1 for one step).
/// @param color Fill colour (translucent by default).
/// @return @p plot, for chaining.
/// @throws std::invalid_argument If sizes mismatch, x does not increase, or lower > upper.
/// @par Example
/// @code
/// auto plt = dm::graphics::RPlot::create();
/// dm::graphics::add_step_ribbon(plt, {0, 1, 2}, {0.8, 0.6, 0.4}, {1.0, 0.9, 0.7}, 3.0);
/// std::println("{}", plt.series()[0].x.size()); // 12
/// @endcode
/// @see RPlot::steps(), RPlot::ribbon()
RPlot& add_step_ribbon(RPlot& plot, const std::vector<double>& x, const std::vector<double>& lower,
                       const std::vector<double>& upper, double x_end = std::numeric_limits<double>::quiet_NaN(),
                       RGBA color = {37, 99, 235, 0.2});

/// @brief Rootogram style.
enum class RootogramStyle {
  hanging,    ///< Bars of √observed hang from the √expected curve (Tukey's default).
  standing,   ///< Bars of √observed stand on zero, with the √expected curve over them.
  suspended,  ///< Bars of √expected − √observed stand on zero.
};

/// @brief Draws observed against expected counts on a square-root scale (a rootogram, like
///        countreg's `rootogram()`), to check a count model's fit.
///
/// In the hanging style a bar from √e_k − √o_k to √e_k sits under the expected curve at each
/// count k, so a bar ending above zero means too few observed counts and one ending below zero
/// means too many.
/// @param counts Count values k (increasing).
/// @param observed Observed frequency of each count.
/// @param expected Expected frequency of each count under the model.
/// @param style Hanging, standing or suspended.
/// @return The plot, titled "Rootogram" with y label "sqrt(Frequency)".
/// @throws std::invalid_argument If sizes mismatch or a frequency is negative.
/// @par Example
/// @code
/// const auto plt = dm::graphics::rootogram({0, 1, 2}, {4, 9, 1}, {4, 4, 4});
/// std::println("{}", plt.series()[1].y[0]); // -1 (count 1 hangs from 2 to -1)
/// @endcode
/// @par References
/// - J. W. Tukey (1977). Exploratory Data Analysis. Addison-Wesley.
/// - C. Kleiber and A. Zeileis (2016). "Visualizing Count Data Regressions Using Rootograms".
///   The American Statistician 70(3), 296-303. doi:10.1080/00031305.2016.1173590
RPlot rootogram(const std::vector<double>& counts, const std::vector<double>& observed,
                const std::vector<double>& expected, RootogramStyle style = RootogramStyle::hanging);

/// @brief Options for small_multiples().
/// @par Example
/// @code
/// dm::graphics::SmallMultipleOptions o{.columns = 3};
/// std::println("{}", o.columns); // 3
/// @endcode
struct SmallMultipleOptions {
  std::size_t columns{0};   ///< Panels per row; 0 chooses ⌈√levels⌉.
  bool share_x{true};       ///< Give every panel the same x limits.
  bool share_y{true};       ///< Give every panel the same y limits.
  std::size_t panel_width{360};  ///< Width per panel in pixels.
  std::size_t panel_height{300}; ///< Height per panel in pixels.
  std::string title;        ///< Figure title.
};

/// @brief Draws one panel per level of a factor with shared axes (facet_wrap()), calling
///        @p draw to fill each panel.
///
/// Each panel starts as an empty RPlot titled with its level. After every panel is drawn the
/// union of their data ranges (5% padded) becomes each panel's limits on the shared axes, so
/// panels compare directly. Panels are then laid out row by row.
/// @param levels Panel titles, one per panel.
/// @param draw Callback drawing panel k into the given plot.
/// @param options Columns, sharing and size.
/// @return The layout.
/// @throws std::invalid_argument If there are no levels.
/// @par Example
/// @code
/// const auto fig = dm::graphics::small_multiples({"a", "b"}, [](dm::graphics::RPlot& p, std::size_t k) {
///   p.points({0.0, 1.0}, {0.0, 1.0 + k});
/// });
/// std::println("{}", fig.to_svg().find(">b<") != std::string::npos); // true
/// @endcode
/// @par References
/// - E. R. Tufte (1983). The Visual Display of Quantitative Information. Graphics Press.
/// - H. Wickham. ggplot2 `facet_wrap()`: https://ggplot2.tidyverse.org/reference/facet_wrap.html
RLayout small_multiples(const std::vector<std::string>& levels,
                        const std::function<void(RPlot&, std::size_t)>& draw, const SmallMultipleOptions& options = {});

/// @brief Scatter facets of y against x split by a grouping label, via small_multiples().
/// @param x Horizontal coordinates.
/// @param y Vertical coordinates.
/// @param group Group label of each point; levels appear in first-seen order.
/// @param options Columns, sharing and size.
/// @return The layout.
/// @throws std::invalid_argument If sizes mismatch or the data are empty.
/// @par Example
/// @code
/// const auto fig = dm::graphics::small_multiples({1, 2, 3}, {1, 2, 3}, {"u", "v", "u"});
/// std::println("{}", fig.to_svg().find(">v<") != std::string::npos); // true
/// @endcode
RLayout small_multiples(const std::vector<double>& x, const std::vector<double>& y, const std::vector<std::string>& group,
                        const SmallMultipleOptions& options = {});

} // namespace datamunge::graphics
