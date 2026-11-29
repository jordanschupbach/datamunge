#pragma once

/// @file fields.hpp
/// @brief Vector fields, streamlines and biplot arrows: layers that draw directions over a plane,
///        for gradients, phase portraits, flows and variable loadings over score plots.

#include <datamunge/plot/plot.hpp>

#include <array>
#include <cstddef>
#include <functional>
#include <string>
#include <vector>

namespace datamunge::graphics {

/// @brief A planar vector field: the vector (u, v) at the point (x, y).
using VectorField2D = std::function<std::array<double, 2>(double x, double y)>;

/// @brief Draws arrows of a vector field on an n × n grid over @p box, scaled so the longest
///        arrow spans @p fill of a grid cell (R's `quiver`-style plots, matplotlib's `quiver()`).
/// @param plot Plot to draw on.
/// @param field The field.
/// @param box {x_min, x_max, y_min, y_max}.
/// @param n Grid points per axis (at least 2).
/// @param color Arrow colour.
/// @param fill Longest arrow length as a share of the cell size (default 0.9).
/// @return The scale factor applied to the field vectors.
/// @throws std::invalid_argument If the box is not increasing.
/// @par Example
/// @code
/// auto plt = dm::graphics::RPlot::create();
/// const double s = dm::graphics::add_vector_field(plt, [](double x, double y) {
///   return std::array<double, 2>{-y, x}; }, {-1, 1, -1, 1}, 3);
/// std::println("{:.3f}", s); // 0.636
/// @endcode
/// @see add_streamlines(), RPlot::arrows()
double add_vector_field(RPlot& plot, const VectorField2D& field, const std::array<double, 4>& box, std::size_t n = 15,
                        RGBA color = {55, 65, 81}, double fill = 0.9);

/// @brief Traces a streamline of @p field from @p start with fixed-step fourth-order Runge–Kutta
///        integration until it leaves @p box, stalls, or reaches @p max_steps.
/// @param field The field.
/// @param start Starting point {x, y}.
/// @param box {x_min, x_max, y_min, y_max}.
/// @param step Integration step in time units (negative traces backwards).
/// @param max_steps Maximum number of steps.
/// @return {x coordinates, y coordinates}, starting with @p start.
/// @par Example
/// @code
/// const auto s = dm::graphics::streamline([](double, double) { return std::array<double, 2>{1, 0}; },
///                                         {0, 0}, {-1, 1, -1, 1}, 0.25, 100);
/// std::println("{} {}", s[0].size(), s[0].back()); // 5 1
/// @endcode
/// @par References
/// - W. H. Press et al. (2007). Numerical Recipes, 3rd ed., §17.1 (classical Runge–Kutta).
std::array<std::vector<double>, 2> streamline(const VectorField2D& field, std::array<double, 2> start,
                                              const std::array<double, 4>& box, double step = 0.01,
                                              std::size_t max_steps = 2000);

/// @brief Draws streamlines of @p field seeded on an n × n grid over @p box, traced both forward
///        and backward from each seed, with an arrow head showing the forward direction.
/// @param plot Plot to draw on.
/// @param field The field.
/// @param box {x_min, x_max, y_min, y_max}.
/// @param n Seeds per axis (at least 1).
/// @param color Line colour.
/// @return Number of streamlines drawn.
/// @throws std::invalid_argument If the box is not increasing.
/// @par Example
/// @code
/// auto plt = dm::graphics::RPlot::create();
/// const auto k = dm::graphics::add_streamlines(plt, [](double x, double y) {
///   return std::array<double, 2>{-y, x}; }, {-1, 1, -1, 1}, 2);
/// std::println("{}", k); // 4
/// @endcode
std::size_t add_streamlines(RPlot& plot, const VectorField2D& field, const std::array<double, 4>& box, std::size_t n = 6,
                            RGBA color = {37, 99, 235});

/// @brief Scale factor that makes the longest of @p loadings reach @p share of the largest score
///        distance from the origin, the shared convention for overlaying arrows on scores.
/// @param scores Score coordinates {x, y} per observation.
/// @param loadings Loading coordinates {x, y} per variable.
/// @param share Target share (default 0.8).
/// @return The factor (1 when the loadings are all zero).
/// @par Example
/// @code
/// std::println("{}", dm::graphics::biplot_scale({{2, 0}, {0, -4}}, {{0.5, 0}}, 0.8)); // 6.4
/// @endcode
double biplot_scale(const std::vector<std::array<double, 2>>& scores, const std::vector<std::array<double, 2>>& loadings,
                    double share = 0.8);

/// @brief Overlays labelled arrows from the origin to scale × loading for each variable (the
///        variable vectors of a biplot).
/// @param plot Plot to draw on (usually already holding the scores).
/// @param loadings Loading coordinates {x, y} per variable.
/// @param labels One label per variable.
/// @param scale Multiplier applied to every loading (see biplot_scale()).
/// @param color Arrow and label colour.
/// @return @p plot, for chaining.
/// @throws std::invalid_argument If labels and loadings differ in length.
/// @par Example
/// @code
/// auto plt = dm::graphics::RPlot::create();
/// dm::graphics::add_biplot_arrows(plt, {{1, 0}, {0, 1}}, {"a", "b"}, 2.0);
/// std::println("{}", plt.series().back().label); // b
/// @endcode
/// @par References
/// - K. R. Gabriel (1971). "The Biplot Graphic Display of Matrices with Application to Principal
///   Component Analysis". Biometrika 58(3), 453-467. doi:10.1093/biomet/58.3.453
RPlot& add_biplot_arrows(RPlot& plot, const std::vector<std::array<double, 2>>& loadings,
                         const std::vector<std::string>& labels, double scale = 1.0, RGBA color = {220, 38, 38});

} // namespace datamunge::graphics
