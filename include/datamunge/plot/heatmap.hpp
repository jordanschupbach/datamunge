#pragma once

/// @file heatmap.hpp
/// @brief Continuous colour scales, annotated heatmaps, colour-bar legends and filled contours
///        for RPlot, shared by confusion matrices, correlation matrices, hyperparameter grids,
///        probability surfaces and every other figure that maps a value to a colour.

#include <datamunge/plot/plot.hpp>

#include <array>
#include <cstddef>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace datamunge::graphics {

/// @brief A continuous map from numbers to colours: sequential (low to high) or diverging
///        (two hues meeting at a centre value), like ggplot2's `scale_fill_gradient()` and
///        `scale_fill_gradient2()`.
///
/// A value v is first mapped to a position t in [0, 1]. Sequential scales use
/// t = (v − low)/(high − low). Diverging scales (a finite @ref center) map [low, center] to
/// [0, ½] and [center, high] to [½, 1], so the centre always gets the palette's middle colour
/// even when the range is lopsided. Positions outside [0, 1] are clamped. The colour is then
/// interpolated linearly between the two nearest palette entries. NaN gets @ref missing. A zero
/// range maps every finite value to the middle colour.
///
/// @par Example
/// @code
/// const auto s = dm::graphics::ColorScale::diverging(-1.0, 2.0);
/// std::println("{} {} {}", s.position(-1.0), s.position(0.0), s.position(1.0)); // 0 0.5 0.75
/// @endcode
///
/// @par References
/// - H. Wickham. ggplot2 `scale_colour_gradient2()`: https://ggplot2.tidyverse.org/reference/scale_gradient.html
/// - C. Brewer, ColorBrewer 2.0 (sequential and diverging schemes): https://colorbrewer2.org
///
/// @see sequential(), diverging(), add_color_bar(), add_heatmap()
struct ColorScale {
  std::vector<RGBA> palette;  ///< Colours from low to high (at least one); interpolated linearly.
  double low{0.0};            ///< Value at position 0.
  double high{1.0};           ///< Value at position 1.

  /// @brief Diverging centre (position ½); NaN (the default) makes the scale sequential.
  double center{std::numeric_limits<double>::quiet_NaN()};
  RGBA missing{190, 190, 190};  ///< Colour for NaN values (default mid grey).

  /// @brief Builds a sequential scale from @p low to @p high.
  /// @param low Value given the first colour.
  /// @param high Value given the last colour.
  /// @param palette Colours, low to high; empty (the default) uses viridis_colors(256).
  /// @return The scale.
  /// @throws std::invalid_argument If low or high is not finite.
  /// @par Example
  /// @code
  /// const auto s = dm::graphics::ColorScale::sequential(0.0, 10.0);
  /// std::println("{} {}", s.position(2.5), s(0.0).r); // 0.25 68
  /// @endcode
  static ColorScale sequential(double low, double high, std::vector<RGBA> palette = {});

  /// @brief Builds a diverging scale whose middle colour sits at @p center.
  /// @param low Value given the first colour (at most center).
  /// @param high Value given the last colour (at least center).
  /// @param center Value given the middle colour (default 0).
  /// @param palette Colours, low to high; empty (the default) uses diverging_colors(255), blue
  ///        through white to red.
  /// @return The scale.
  /// @throws std::invalid_argument If a bound is not finite or center lies outside [low, high].
  /// @par Example
  /// See the ColorScale class example.
  static ColorScale diverging(double low, double high, double center = 0.0, std::vector<RGBA> palette = {});

  /// @brief Builds a sequential scale spanning the finite values of @p values.
  /// @param values Values whose finite minimum and maximum become low and high.
  /// @param palette Colours, low to high; empty uses viridis_colors(256).
  /// @return The scale; [0, 1] when no value is finite.
  /// @par Example
  /// @code
  /// const auto s = dm::graphics::ColorScale::fit({3.0, NAN, 7.0});
  /// std::println("{} {}", s.low, s.high); // 3 7
  /// @endcode
  static ColorScale fit(const std::vector<double>& values, std::vector<RGBA> palette = {});

  /// @brief Builds a diverging scale symmetric about @p center that covers every finite value.
  /// @param values Values to cover.
  /// @param center Centre value (default 0).
  /// @param palette Colours, low to high; empty uses diverging_colors(255).
  /// @return The scale with low = center − m and high = center + m, m the largest finite
  ///         distance from the centre (1 when there is none).
  /// @par Example
  /// @code
  /// const auto s = dm::graphics::ColorScale::fit_diverging({-0.2, 0.8});
  /// std::println("{} {}", s.low, s.high); // -0.8 0.8
  /// @endcode
  static ColorScale fit_diverging(const std::vector<double>& values, double center = 0.0,
                                  std::vector<RGBA> palette = {});

  /// @brief Returns whether the scale is diverging (has a finite centre).
  /// @return True for diverging scales.
  bool is_diverging() const noexcept;

  /// @brief Position of @p value on the scale, clamped to [0, 1].
  /// @param value Value to place.
  /// @return The position, or NaN for a NaN value.
  /// @par Example
  /// See the ColorScale class example.
  double position(double value) const;

  /// @brief Colour of @p value.
  /// @param value Value to colour.
  /// @return The interpolated colour, or @ref missing for NaN.
  /// @throws std::invalid_argument If the palette is empty.
  /// @par Example
  /// See sequential().
  RGBA operator()(double value) const;

  /// @brief Value at position @p t in [0, 1]; the inverse of position() inside the range.
  /// @param t Position (clamped to [0, 1]).
  /// @return The value.
  /// @par Example
  /// @code
  /// const auto s = dm::graphics::ColorScale::diverging(-1.0, 3.0);
  /// std::println("{} {}", s.value_at(0.25), s.value_at(0.75)); // -0.5 1.5
  /// @endcode
  double value_at(double t) const;
};

/// @brief Black or white, whichever reads better on @p background, for text drawn on a
///        coloured cell (uses WCAG relative luminance).
/// @param background Cell colour.
/// @return Near-black (17, 24, 39) on light colours, white on dark ones.
/// @par Example
/// @code
/// std::println("{} {}", dm::graphics::contrasting_text(dm::RGB{255, 255, 255}).r,
///              dm::graphics::contrasting_text(dm::RGB{0, 0, 80}).r); // 17 255
/// @endcode
/// @par References
/// - W3C (2008). Web Content Accessibility Guidelines 2.0, relative luminance:
///   https://www.w3.org/TR/WCAG20/#relativeluminancedef
RGBA contrasting_text(RGBA background);

/// @brief Round-number tick values covering [@p low, @p high], like R's `pretty()`.
/// @param low Lower end.
/// @param high Upper end (at least low).
/// @param target Approximate number of intervals (default 5).
/// @return Increasing ticks of step 1, 2, 2.5 or 5 times a power of ten, all inside the range;
///         {low} when the range is zero.
/// @par Example
/// @code
/// const auto t = dm::graphics::pretty_ticks(0.0, 1.0);
/// std::println("{} {} {}", t.size(), t[1], t.back()); // 6 0.2 1
/// @endcode
/// @par References
/// - R `pretty()`: https://stat.ethz.ch/R-manual/R-devel/library/base/html/pretty.html
std::vector<double> pretty_ticks(double low, double high, std::size_t target = 5);

/// @brief Formats @p value with at most @p digits decimals, trimming trailing zeros.
/// @param value Number to print; NaN prints as "NA".
/// @param digits Maximum decimals (default 2).
/// @return Text such as "0.5", "12" or "-0.25".
/// @par Example
/// @code
/// std::println("{} {} {}", dm::graphics::format_value(0.5), dm::graphics::format_value(12.0),
///              dm::graphics::format_value(1.0 / 3, 3)); // 0.5 12 0.333
/// @endcode
std::string format_value(double value, int digits = 2);

/// @brief Options for add_heatmap() and heatmap().
/// @par Example
/// @code
/// dm::graphics::HeatmapOptions o{.row_labels = {"a", "b"}, .show_values = true};
/// std::println("{}", o.row_labels.size()); // 2
/// @endcode
struct HeatmapOptions {
  std::vector<std::string> row_labels;     ///< One label per row, top to bottom; empty for none.
  std::vector<std::string> col_labels;     ///< One label per column, left to right; empty for none.
  std::optional<ColorScale> scale;         ///< Colour scale; unset fits one to the data.
  bool        diverging{false};            ///< When scale is unset: fit a diverging scale about center.
  double      center{0.0};                 ///< Diverging centre used when scale is unset.
  bool        show_values{false};          ///< Write each value in its cell.
  int         digits{2};                   ///< Decimals for the cell values.

  /// @brief Optional text per cell (rows × columns) that replaces the formatted values.
  std::vector<std::vector<std::string>> cell_text;
  double      font_size{13.0};             ///< Cell-text size in pixels.
  bool        color_bar{true};             ///< Add a colour bar to the right.
  std::string color_bar_label;             ///< Title above the colour bar.
  RGBA        cell_border{255, 255, 255};  ///< Line between cells; alpha 0 hides it.
};

/// @brief Draws a matrix as a grid of coloured cells, row 0 at the top, with optional row and
///        column labels, cell values and a colour bar (R's `heatmap()` without reordering,
///        seaborn's `heatmap(annot=True)`).
///
/// Cell (i, j) is the unit square centred on (j, rows − 1 − i), so x runs over columns and y
/// over rows from the bottom. Labels become tick labels; NaN cells are drawn in the scale's
/// missing colour without text. Text colour switches between black and white with the cell
/// colour. The plot's grid is turned off and its limits are set to the matrix (plus the colour
/// bar).
///
/// @param plot Plot to draw on.
/// @param values Matrix, values[row][column]; all rows the same nonzero length.
/// @param options Labels, scale, cell text and colour bar.
/// @return @p plot, for chaining.
/// @throws std::invalid_argument If the matrix is empty or ragged, or the labels or cell text do
///         not match its shape.
///
/// @par Example
/// @code
/// auto plt = dm::graphics::RPlot::create();
/// dm::graphics::add_heatmap(plt, {{1, 2}, {3, 4}}, {.show_values = true, .color_bar = false});
/// std::println("{}", plt.series().size()); // 9 (4 cells, 4 values, 1 border layer)
/// @endcode
///
/// @par References
/// - R `heatmap()`: https://stat.ethz.ch/R-manual/R-devel/library/stats/html/heatmap.html
/// - L. Wilkinson and M. Friendly (2009). "The History of the Cluster Heat Map". The American
///   Statistician 63(2), 179-184. doi:10.1198/tas.2009.0033
///
/// @see heatmap(), add_color_bar(), ColorScale
RPlot& add_heatmap(RPlot& plot, const std::vector<std::vector<double>>& values, const HeatmapOptions& options = {});

/// @brief A new plot holding add_heatmap() of @p values, with empty axis labels.
/// @param values Matrix, values[row][column].
/// @param options Labels, scale, cell text and colour bar.
/// @return The plot.
/// @throws std::invalid_argument As add_heatmap().
/// @par Example
/// @code
/// const auto plt = dm::graphics::heatmap({{0.2, 0.8}, {0.6, 0.4}},
///                                        {.row_labels = {"r1", "r2"}, .col_labels = {"c1", "c2"}});
/// std::println("{}", plt.x_label_text().empty()); // true
/// @endcode
RPlot heatmap(const std::vector<std::vector<double>>& values, const HeatmapOptions& options = {});

/// @brief Options for add_color_bar().
/// @par Example
/// @code
/// dm::graphics::ColorBarOptions o{.label = "density"};
/// std::println("{}", o.label); // density
/// @endcode
struct ColorBarOptions {
  std::string label;            ///< Title above the bar; empty for none.
  std::vector<double> ticks;    ///< Tick values; empty uses pretty_ticks() of the scale's range.
  int    digits{2};             ///< Decimals for tick labels.
  std::size_t steps{64};        ///< Number of colour steps drawn.
  double width_fraction{0.045}; ///< Bar width as a share of the plot's x span.
  double gap_fraction{0.04};    ///< Gap between the data and the bar, as a share of the x span.
  double font_size{11.0};       ///< Tick-label size in pixels.
};

/// @brief Adds a continuous colour-scale legend to the right of the data: a vertical strip of
///        colour steps from the scale's low (bottom) to high (top), with tick labels.
///
/// The bar is drawn in data coordinates just right of the current data (or the plot's x limits
/// when set) and spans the y range, and the x limits are widened to make room for it and its
/// labels. Call it after drawing the data.
///
/// @param plot Plot to draw on (must already hold data or limits).
/// @param scale The colour scale used by the data.
/// @param options Label, ticks and sizes.
/// @return @p plot, for chaining.
/// @throws std::invalid_argument If the plot has no data and no limits, or steps is zero.
///
/// @par Example
/// @code
/// const auto scale = dm::graphics::ColorScale::sequential(0.0, 1.0);
/// auto plt = dm::graphics::RPlot::create().points({0, 1}, {0, 1});
/// dm::graphics::add_color_bar(plt, scale, {.label = "p", .steps = 10});
/// std::println("{} {}", plt.series().size(), plt.x_max() > 1); // 25 true
/// @endcode
///
/// @see ColorScale, add_heatmap(), add_filled_contours()
RPlot& add_color_bar(RPlot& plot, const ColorScale& scale, const ColorBarOptions& options = {});

/// @brief Options for add_filled_contours().
/// @par Example
/// @code
/// dm::graphics::FilledContourOptions o{.levels = {0.25, 0.5, 0.75}};
/// std::println("{}", o.levels.size()); // 3
/// @endcode
struct FilledContourOptions {
  std::vector<double> levels;       ///< Band edges, increasing; empty uses pretty_ticks() of z.
  std::optional<ColorScale> scale;  ///< Band colours (each band takes its midpoint's colour); unset fits z.
  bool  draw_lines{true};           ///< Draw a contour line at every interior level.
  RGBA  line_color{55, 65, 81, 0.6};///< Contour-line colour.
  double line_width{0.8};           ///< Contour-line width in pixels.
  bool  color_bar{false};           ///< Add a colour bar for the scale.
  std::string color_bar_label;      ///< Colour-bar title.
};

/// @brief Band of @p value among filled-contour @p levels, as add_filled_contours() colours it.
///
/// Exposed so callers and tests can check the shading without parsing polygons. Band k holds
/// values in [levels[k], levels[k+1]); values below the first level get band 0 and values at or
/// above the last get the last band.
/// @param levels Increasing band edges (at least 2).
/// @param value Value to classify.
/// @return The band index in [0, levels.size() − 2].
/// @par Example
/// @code
/// std::println("{}", dm::graphics::contour_band({0.0, 0.5, 1.0}, 0.7)); // 1
/// @endcode
std::size_t contour_band(const std::vector<double>& levels, double value);

/// @brief Shades the bands between contour levels of a gridded surface, like R's
///        `filled.contour()` and matplotlib's `contourf()`.
///
/// The surface is bilinearly interpolated on a grid four times finer than the input, and each
/// fine cell is coloured by the band of its centre value; runs of equal cells along a row are
/// merged into rectangles, so boundaries are accurate to a quarter of the input spacing. Contour
/// lines at the interior levels are then drawn with RPlot::contour().
///
/// @param plot Plot to draw on.
/// @param x Grid x coordinates, increasing (at least 2).
/// @param y Grid y coordinates, increasing (at least 2).
/// @param z Values, z[i][j] at (x[i], y[j]); NaN cells are left empty.
/// @param options Levels, colours, lines and colour bar.
/// @return @p plot, for chaining; the axis limits are set to the grid.
/// @throws std::invalid_argument If the grid shapes do not match, coordinates do not increase,
///         or levels are not increasing.
///
/// @par Example
/// @code
/// auto plt = dm::graphics::RPlot::create();
/// dm::graphics::add_filled_contours(plt, {0, 1}, {0, 1}, {{0, 1}, {1, 2}}, {.levels = {0, 1, 2}});
/// std::println("{}", plt.series().size() > 2); // true
/// @endcode
///
/// @par References
/// - R `filled.contour()`: https://stat.ethz.ch/R-manual/R-devel/library/graphics/html/filled.contour.html
///
/// @see add_color_bar(), RPlot::contour()
RPlot& add_filled_contours(RPlot& plot, const std::vector<double>& x, const std::vector<double>& y,
                           const std::vector<std::vector<double>>& z, const FilledContourOptions& options = {});

/// @brief Bounding box {x_min, x_max, y_min, y_max} of a plot's data, or its limits when set.
/// @param plot Plot to measure.
/// @return The box; NaNs when the plot has neither data nor limits.
/// @par Example
/// @code
/// const auto b = dm::graphics::data_bounds(dm::graphics::RPlot::create().points({1, 3}, {2, 5}));
/// std::println("{} {} {} {}", b[0], b[1], b[2], b[3]); // 1 3 2 5
/// @endcode
std::array<double, 4> data_bounds(const Plot& plot);

} // namespace datamunge::graphics
