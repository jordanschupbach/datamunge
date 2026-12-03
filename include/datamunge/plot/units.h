/** @file units.h
 *  @brief Physical lengths (inches, centimetres, millimetres, points) converted to plot pixels
 *         at the CSS/SVG reference resolution of 96 pixels per inch.
 *
 *  C++: datamunge/plot/units.hpp (`units::Length` and its unit structs stay constexpr C++ and
 *  use the same formulas; `Length::to_pixels()` calls datamunge_plot_length_to_pixels()).
 */
#ifndef DATAMUNGE_PLOT_UNITS_H
#define DATAMUNGE_PLOT_UNITS_H

#include <datamunge/base/export.h>
#include <datamunge/base/status.h>
#include <stddef.h>

DATAMUNGE_C_BEGIN

/** @brief Pixels per inch used by every conversion (1in = 96px, as in CSS and SVG). */
#define DATAMUNGE_PLOT_PIXELS_PER_INCH 96.0

/** @brief A length unit (C++ `units::px`, `inch`, `cm`, `mm`, `pt`). */
typedef enum datamunge_plot_LengthUnit {
  DATAMUNGE_PLOT_PX = 0,   /**< Pixels. */
  DATAMUNGE_PLOT_INCH = 1, /**< Inches (96 px). */
  DATAMUNGE_PLOT_CM = 2,   /**< Centimetres (2.54 per inch). */
  DATAMUNGE_PLOT_MM = 3,   /**< Millimetres (25.4 per inch). */
  DATAMUNGE_PLOT_PT = 4    /**< Typographic points (72 per inch). */
} datamunge_plot_LengthUnit;

/** @brief Converts @p value in @p unit to (fractional) pixels.
 *  @param value The length.
 *  @param unit Its unit; an unknown unit is treated as pixels.
 *  @return The length in pixels. */
DATAMUNGE_C_API double datamunge_plot_length_pixels(double value, datamunge_plot_LengthUnit unit);

/** @brief Rounds a length in pixels to a whole number of pixels for a plot's size.
 *  @param pixels The length in pixels.
 *  @param out Receives the rounded length.
 *  @return DATAMUNGE_OK, or DATAMUNGE_INVALID_ARGUMENT ("units::Length: a plot dimension must
 *          be at least one pixel, got <pixels>px") when @p pixels is not finite or rounds to
 *          less than one. */
DATAMUNGE_C_API datamunge_status datamunge_plot_length_to_pixels(double pixels, size_t* out);

DATAMUNGE_C_END

#endif /* DATAMUNGE_PLOT_UNITS_H */
