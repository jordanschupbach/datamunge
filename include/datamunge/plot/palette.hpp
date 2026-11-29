#pragma once

/// @file palette.hpp
/// @brief Shared categorical, sequential and diverging palettes for model figures, so that class
///        k has the same colour in every classifier's regions, curves and matrices.
///
/// The categorical palette lives here. Continuous values use ColorScale::sequential() (default
/// viridis_colors()) and ColorScale::diverging() (default diverging_colors(), blue through white
/// to red), declared in heatmap.hpp. Every model figure takes its class colours from
/// class_color(); LDA keeps the Tableau10 palette of its pairs plot.
/// @see class_palette(), ColorScale, viridis_colors(), diverging_colors()

#include <datamunge/plot/plot.hpp>

#include <cstddef>
#include <vector>

namespace datamunge::graphics {

/// @brief The library's categorical palette for classes, clusters and series: six strong colours
///        (blue, red, green, amber, pink, cyan).
///
/// The fifth colour is pink rather than violet: under simulated deuteranopia violet was almost
/// identical to the blue of the first class (ΔE*ab 1.7), while with pink every pair stays at least
/// 10.7 apart under each dichromacy (see palette_check()). Lightness alone does not separate all
/// pairs (greyscale), so figures with several groups also vary the marker shape (class_marker()).
/// @return The palette; index it modulo its size (see class_color()).
/// @par Example
/// @code
/// std::println("{} {}", dm::graphics::class_palette().size(), dm::graphics::class_palette()[1].r); // 6 220
/// @endcode
inline const std::vector<RGBA>& class_palette() {
  static const std::vector<RGBA> p{{37, 99, 235}, {220, 38, 38}, {22, 163, 74},
                                   {217, 119, 6}, {219, 39, 119}, {8, 145, 178}};
  return p;
}

/// @brief Colour of class @p k in class_palette(), cycling past the sixth.
/// @param k Class index.
/// @return The colour.
/// @par Example
/// @code
/// std::println("{}", dm::graphics::class_color(6).b); // 235
/// @endcode
inline RGBA class_color(std::size_t k) { return class_palette()[k % class_palette().size()]; }

/// @brief Marker radii by class (larger for later classes), an older redundant encoding; prefer
///        class_marker().
/// @param k Class index.
/// @return Marker radius in pixels, cycling through 3.5, 4.5 and 5.5.
/// @par Example
/// @code
/// std::println("{}", dm::graphics::class_marker_size(1)); // 4.5
/// @endcode
inline double class_marker_size(std::size_t k) { return 3.5 + static_cast<double>(k % 3); }

/// @brief Marker shape of class @p k, so that groups differ in shape as well as colour: circle,
///        triangle, square, diamond, cross, cycling.
/// @param k Class index.
/// @return The shape.
/// @par Example
/// @code
/// std::println("{}", dm::graphics::class_marker(1) == dm::graphics::MarkerShape::Triangle); // true
/// @endcode
/// @see class_color(), RPlot::marker()
inline MarkerShape class_marker(std::size_t k) {
  static constexpr MarkerShape shapes[]{MarkerShape::Circle, MarkerShape::Triangle, MarkerShape::Square,
                                        MarkerShape::Diamond, MarkerShape::Cross};
  return shapes[k % 5];
}

} // namespace datamunge::graphics
