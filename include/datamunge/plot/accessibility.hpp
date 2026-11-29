#pragma once
/// @file accessibility.hpp
/// @brief Accessibility checks for figures: simulated colour-vision deficiencies, a palette
///        distinguishability check and plain-text figure descriptions for alt text.
#include <datamunge/plot/plot.hpp>

#include <cstddef>
#include <string>
#include <vector>

namespace datamunge::graphics {

/// @brief A kind of colour vision to simulate.
enum class ColorVision {
  Normal,        ///< Typical trichromatic vision (no change).
  Protanopia,    ///< No long-wavelength (red) cones.
  Deuteranopia,  ///< No medium-wavelength (green) cones; the most common deficiency.
  Tritanopia,    ///< No short-wavelength (blue) cones.
  Greyscale,     ///< Luminance only, as in greyscale printing (and achromatopsia).
};

/// @brief Simulates how a colour appears under a colour-vision deficiency, by the full-severity
///        matrices of Machado, Oliveira and Fernandes (2009) applied in linear RGB.
/// @param color The colour (alpha is kept).
/// @param vision The vision to simulate.
/// @return The simulated colour.
/// @par Example
/// @code
/// const auto g = dm::graphics::simulate_color_vision({255, 0, 0}, dm::graphics::ColorVision::Greyscale);
/// std::println("{} {} {}", g.r, g.g, g.b); // 127 127 127
/// @endcode
/// @par References
/// - G. M. Machado, M. M. Oliveira and L. A. F. Fernandes (2009). A physiologically-based model for simulation of color vision deficiency. IEEE TVCG 15(6), 1291–1298.
/// @see palette_check()
[[nodiscard]] RGBA simulate_color_vision(RGBA color, ColorVision vision);

/// @brief Perceptual difference of two colours: the CIE 1976 ΔE*ab distance in CIELAB (D65).
///        About 2 is just noticeable; 10 or more is easy to tell apart at a glance.
/// @param a First colour.
/// @param b Second colour.
/// @return ΔE*ab.
/// @par Example
/// @code
/// std::println("{:.0f}", dm::graphics::color_difference({0, 0, 0}, {255, 255, 255})); // 100
/// @endcode
/// @see palette_check()
[[nodiscard]] double color_difference(RGBA a, RGBA b);

/// @brief The least distinguishable pair of a palette under one kind of vision.
struct PaletteCheck {
  ColorVision vision{ColorVision::Normal};  ///< Simulated vision.
  double min_difference{0};                 ///< Smallest ΔE*ab between two simulated colours.
  std::size_t first{0};                     ///< Index of one colour of that pair.
  std::size_t second{0};                    ///< Index of the other.
};

/// @brief Checks how distinguishable a categorical palette stays under normal vision, the three
///        dichromacies and greyscale.
/// @param palette At least two colours.
/// @return One row per ColorVision value, in declaration order.
/// @throws std::invalid_argument If @p palette has fewer than two colours.
/// @par Example
/// @code
/// const auto c = dm::graphics::palette_check({{0, 0, 0}, {255, 255, 255}});
/// std::println("{} {:.0f}", c.size(), c[4].min_difference); // 5 100
/// @endcode
/// @see class_palette(), class_marker()
[[nodiscard]] std::vector<PaletteCheck> palette_check(const std::vector<RGBA>& palette);

/// @brief A plain-text description of a plot for alt text: title and subtitle, the axes with their
///        ranges, and each layer by kind, label and size.
/// @param plot The plot.
/// @return One paragraph.
/// @par Example
/// @code
/// auto p = dm::graphics::RPlot::create();
/// p.points({1, 2, 3}, {4, 5, 6}, "obs").title("T").x_label("x").y_label("y");
/// std::println("{}", dm::graphics::describe(p)); // T. x axis "x" from 1 to 3; y axis "y" from 4 to 6. Layers: points "obs" (3).
/// @endcode
/// @see describe(const RLayout&)
[[nodiscard]] std::string describe(const Plot& plot);

/// @brief A plain-text description of a layout: its title and each panel by describe().
/// @param layout The layout.
/// @return One paragraph per panel, numbered in reading order.
/// @par Example
/// @code
/// auto p = dm::graphics::RPlot::create();
/// p.line({0, 1}, {0, 1}).title("A");
/// const auto l = dm::graphics::RLayout::create(1, 1).add(p);
/// std::println("{}", dm::graphics::describe(l).substr(0, 18)); // 1 panel. Panel 1: 
/// @endcode
/// @see describe(const Plot&)
[[nodiscard]] std::string describe(const RLayout& layout);

}  // namespace datamunge::graphics
