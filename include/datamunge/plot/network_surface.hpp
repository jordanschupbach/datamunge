#pragma once
/// @file network_surface.hpp
/// @brief The predicted-probability surface of a two-input classifier with the boundaries of its
///        first-layer hidden units, for any small network (or any model with a linear first layer).

#include <datamunge/plot/plot.hpp>

#include <array>
#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace datamunge::graphics {

/// @brief The part of the line a·x + b·y + c = 0 inside a box, or nothing if it misses the box.
/// @param a Coefficient of x.
/// @param b Coefficient of y.
/// @param c Constant.
/// @param box {x_min, x_max, y_min, y_max}.
/// @return The two end points {x0, y0, x1, y1}, or nullopt (also when a = b = 0).
/// @par Example
/// @code
/// const auto s = dm::graphics::clip_line_to_box(1, 0, -0.5, {0, 1, 0, 1}); // x = 0.5
/// std::println("{} {} {} {}", (*s)[0], (*s)[1], (*s)[2], (*s)[3]); // 0.5 0 0.5 1
/// @endcode
/// @see plot_network_surface()
[[nodiscard]] std::optional<std::array<double, 4>> clip_line_to_box(double a, double b, double c, const std::array<double, 4>& box);

/// @brief A dense first layer acting on (possibly standardised) inputs: unit k is active where
///        w0[k]·(x − shift₀)/scale₀ + w1[k]·(y − shift₁)/scale₁ + bias[k] > 0.
struct FirstLayer {
  std::vector<double> w0;            ///< Weight from the first input to each unit.
  std::vector<double> w1;            ///< Weight from the second input to each unit.
  std::vector<double> bias;          ///< Bias of each unit.
  std::array<double, 2> shift{0, 0}; ///< Input centring (e.g. the training means).
  std::array<double, 2> scale{1, 1}; ///< Input scaling (e.g. the training SDs).
};

/// @brief Options for plot_network_surface().
struct NetworkSurfaceOptions {
  std::string title;                          ///< Plot title.
  std::array<std::string, 2> class_names{"class 0", "class 1"};  ///< Legend names.
  std::size_t grid{80};                       ///< Grid points per axis.
  double padding{0.08};                       ///< Share of each data range added on both sides.
  std::string x_label{"x"};                   ///< x-axis label.
  std::string y_label{"y"};                   ///< y-axis label.
};

/// @brief Draws P(class 1) as filled bands (0.1 steps) with the 0.5 decision boundary drawn bold,
///        the first-layer hidden-unit boundaries as thin lines, and the observations by class.
///
/// Subtitle: "U hidden units, V cross the plot; training accuracy A%". Units whose boundary
/// misses the plot are on (or off) everywhere shown and add only a constant there.
/// @param x First input of each observation.
/// @param y Second input.
/// @param labels 0/1 class of each observation.
/// @param probability P(class 1) at a raw input point.
/// @param layer First-layer weights (empty w0: no unit boundaries).
/// @param options Title, names, grid and labels.
/// @return The plot.
/// @throws std::invalid_argument For mismatched sizes, labels other than 0/1, or probabilities outside [0, 1].
/// @par Example
/// @code
/// const auto p = dm::graphics::plot_network_surface({0, 1}, {0, 1}, {0, 1},
///     [](double x, double) { return std::clamp(x, 0.0, 1.0); }, {.w0 = {1}, .w1 = {0}, .bias = {-0.5}});
/// std::println("{}", p.subtitle_text()); // 1 hidden unit, 1 crosses the plot; training accuracy 100%
/// @endcode
/// @see clip_line_to_box(), add_filled_contours()
[[nodiscard]] RPlot plot_network_surface(const std::vector<double>& x, const std::vector<double>& y, const std::vector<int>& labels,
                                         const std::function<double(double, double)>& probability, const FirstLayer& layer,
                                         const NetworkSurfaceOptions& options = {});

} // namespace datamunge::graphics
